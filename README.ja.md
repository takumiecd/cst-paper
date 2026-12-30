# Split Fourier による広幅層の表現と CSTAdam による学習

**石田 匠** · 草稿 v0.3 · [English](README.md)

[日本語 PDF](pdf/cst-ja.pdf) · [英語 PDF](pdf/cst.pdf) · [引用情報](CITATION.cff) · [レビュー記録](REVIEW.ja.md) · [構成計画](ROADMAP.ja.md)

学習変数を幅 $D$ の二乗ではなく線形に抑えたとき、層の中間幅をどれだけ広く保てるか。
Split Fourier の各 Atom は符号付き振幅と両軸の連続位置・スペクトル角を持つ。
各射影に $mD$ 個を使えば、中間幅 $4D$ のフィードフォワードブロックを $10mD$ 個の学習変数で表せる（全結合は $8D^2$）。同じ変数数のバイアスなし全結合の中間幅は $5m$ である。

本草稿 v0.3 では、以下の四本柱を一つの20頁日英バイリンガル原稿に統合・整理した。
1. **理論と最適化（第1–14節）**：Split Fourier 表現、線形予算での近似定理、中心・角度の下限、GELU 幅分離定理、CSTAdam の局所幾何、保護付き一次モーメント輸送、二点校正則、および層種別定数なしで $\mu$P 幅不変性を導く**命題7（自由変数なしの密度スケーリング則）**。
2. **スペクトル実行とシステム（第15節）**：実正規直交半整数周波数基底の等価性（**命題8**）、$n=16384$ までの単一パス NUFFT 合成、重み非保持（`noretain`）実行、直交外れ値分散を内蔵する動的 FP8（`E4M3`）スペクトル行列積、SM120a・SM89 双方での FP32 CSTAdam 単一 GPU 最大メモリ監査（8B 級 `10.67 GiB`／再計算あり `7.04 GiB`、32B 級 `20.33 GiB`）、および占有 SM89 単層速度監査。
3. **監査済み実証結果（第16–18節）**：固定二点則の未知条件転用（GPU 平均誤差 `2.17%`）、同パラメータ狭全結合対照（`56D`/`112D` で全 `18/18` シード勝利）、$D=256\text{–}2048$ にわたる固定 `112D` 転用（FFN 変数比 `6.84%`、`14.6×` 削減、検証差の単調縮小）、混合精度行列積の高速化、および**現代的全層 CST サブワード Transformer（FineWeb-Edu）**での積層 FP8 一致性（BF16-IO 比 `+0.025` nats/tok、Dense 未満の VRAM）と命題7による `-0.197` nats/tok 改善。
4. **関連研究と参考文献（第19–20節）**：Monarch・ACDC・DCLS・LoRA・GaLore・$\mu$P・QuaRot・AdaShift・リーマン適応最適化との厳密比較、適用限界、進行中の 2B/4B/8B 検証枠、および参考文献20件。

## 読み方

- [第1–2節](paper/representation.tex)：表現の定義と厳密な座標補間（命題1）。
- [第3節](paper/approximation.tex)：幅に比例する個数の Atom で近似できる十分条件（定理1）。
- [第4節](paper/coordinates.tex)：中心固定および角度ゼロの下限（命題2–3）。
- [第5–7節](paper/width.tex)：ガウス入力下の GELU 中間幅分離（定理2、[証明](proofs/proof.tex)、[スペクトル補題](proofs/spectrum.tex)）。
- [第8節](paper/geometry.tex)・[第9節](paper/penalty.tex)：Atom の局所計量からの CSTAdam 導出と相互作用省略誤差の評価（命題4–5）。
- [第10節](paper/transport.tex)・[第11節](paper/algorithm.tex)：理想輸送・保護付き一次モーメント輸送と更新手順アルゴリズム1（命題6）。
- [第12節](paper/scaling.tex)・[第13節](paper/response.tex)：正則化積 $K(D,m)$ のスケーリングと二点出力応答校正。
- [第14節](paper/density_law.tex)：層種別に依存しない自由変数なしの密度スケーリング則（命題7）と $D=512\text{–}4096$ 実測照合。
- [第15節](paper/spectral_execution.tex)：実正規直交スペクトル等価性（命題8）、単一パス NUFFT、動的 FP8 行列積、SM120a/SM89 メモリ・占有 SM89 単層速度監査。
- [第16節](paper/empirical_calibration.tex)：初期応答転用（`tp26`）と同パラメータ狭全結合比較（`tf26`）。
- [第17節](paper/empirical_scaling.tex)：$D=2048$ までの線形予算転用（`fg26`・`fj26`・`fw26`）と混合精度行列積（`px26`）。
- [第18節](paper/empirical_modern_llm.tex)：現代的全層 CST サブワード Transformer（FineWeb-Edu）での FP8 対 BF16-IO 一致性と注意層歩幅アブレーション。
- [第19節・参考文献](paper/discussion.tex)：関連研究、適用範囲、2B/4B/8B 進行中検証計画、および参考文献（20件）。

独立査読前の草稿である。実装は [torchcst](https://github.com/takumiecd/torchcst)、監査済み実験手順・記録は [cst-research](https://github.com/takumiecd/cst-research) で管理する。研究 ID の対応表と今後の組み込み枠は [ROADMAP.ja.md](ROADMAP.ja.md) を参照。

## 再現方法

リポジトリのルートで実行する。PDF 生成には LuaLaTeX、latexmk、BibTeX、Libertinus、原ノ味フォント、LuaTeX-ja、TikZ（TeX Live 2025）を使用する。数値検算には Python 3.11+ と PyTorch（CPU）を使用する。

~~~sh
make pdf
make check
~~~

`pdf/` 配下は保存版スナップショットで、新規ビルドは `output/pdf/` に入る。共通原稿 [theory.tex](paper/theory.tex)、`paper/` 配下の各節、[figures](figures/)、[references.bib](paper/references.bib) を編集する。`\bi{英語}{日本語}` の第1引数を正本とする。入口は [main.tex](paper/main.tex) と [main-ja.tex](paper/main-ja.tex)。

任意の参照照合では [torchcst](https://github.com/takumiecd/torchcst)（履歴 `e5805484` および現行 `main`/PR #192 の双方で確認済み）と因子・計量・輸送・公開 `CSTAdam` 更新を照合する：

~~~sh
CUDA_VISIBLE_DEVICES='' PYTHONPATH=../torchcst/src python3 proofs/check_theory.py --torchcst
~~~
