# Split Fourier による広幅層の表現と CSTAdam による学習

**石田 匠** · 草稿 v0.3 · [English](README.md)

[日本語 PDF](pdf/cst-ja.pdf) · [英語 PDF](pdf/cst.pdf) · [引用情報](CITATION.cff) · [レビュー記録](REVIEW.ja.md) · [構成計画](ROADMAP.ja.md)

学習変数を幅 $D$ の二乗ではなく線形に抑えたとき、層の中間幅をどれだけ広く保てるか。
Split Fourier の各 Atom は符号付き振幅と両軸の連続位置・スペクトル角を持つ。
各射影に $mD$ 個を使えば、中間幅 $4D$ のフィードフォワードブロックを $10mD$ 個の学習変数で表せる（全結合は $8D^2$）。同じ変数数のバイアスなし全結合の中間幅は $5m$ である。

本草稿 v0.3 では、以下の三本柱を一つの日英バイリンガル原稿に統合・整理した。
1. **理論（第1–13節）**：Split Fourier 表現、線形予算での近似定理、中心・角度の下限、GELU 幅分離定理、CSTAdam の局所幾何、保護付き一次モーメント輸送、二点校正則。
2. **スペクトル実行とシステム（第14節）**：実正規直交半整数周波数基底の等価性（命題7）、$n=16384$ までの単一パス NUFFT 合成、重み非保持（`noretain`）実行、動的 FP8（`E4M3`）スペクトル行列積、Blackwell SM120a 上での FP32 CSTAdam 単一 GPU 最大メモリ監査（8B 級 `10.67 GiB`／再計算あり `7.04 GiB`、32B 級 `20.33 GiB`）。
3. **監査済み実証結果（第15–17節）**：固定二点則の未知条件転用（GPU 平均誤差 `2.17%`）、同パラメータ狭全結合対照（`56D`/`112D` で全 `18/18` シード勝利）、$D=256\text{–}2048$ にわたる固定 `112D` 転用（FFN 変数比 `6.84%`、`14.6×` 削減、検証差の単調縮小）、混合精度行列積の精度維持と高速化、および進行中の 2B/4B/8B 現代的 LLM スケーリング計画。

## 読み方

- [第1–2節](paper/representation.tex)：表現の定義と厳密な座標補間（命題1）。
- [第3節](paper/approximation.tex)：幅に比例する個数の Atom で近似できる十分条件（定理1）。
- [第4節](paper/coordinates.tex)：中心固定および角度ゼロの下限（命題2–3）。
- [第5–7節](paper/width.tex)：ガウス入力下の GELU 中間幅分離（定理2、[証明](proofs/proof.tex)、[スペクトル補題](proofs/spectrum.tex)）。
- [第8節](paper/geometry.tex)・[第9節](paper/penalty.tex)：Atom の局所計量からの CSTAdam 導出と相互作用省略誤差の評価（命題4–5）。
- [第10節](paper/transport.tex)・[第11節](paper/algorithm.tex)：理想輸送・保護付き一次モーメント輸送と更新手順アルゴリズム1（命題6）。
- [第12節](paper/scaling.tex)・[第13節](paper/response.tex)：正則化積 $K(D,m)$ のスケーリングと二点出力応答校正。
- [第14節](paper/spectral_execution.tex)：実正規直交スペクトル等価性（命題7）、単一パス NUFFT、動的 FP8 行列積、Blackwell SM120a メモリ監査。
- [第15節](paper/empirical_calibration.tex)：初期応答転用（`tp26`）と同パラメータ狭全結合比較（`tf26`）。
- [第16節](paper/empirical_scaling.tex)：$D=2048$ までの線形予算転用（`fg26`・`fj26`・`fw26`）と混合精度行列積（`px26`）。
- [第17節](paper/discussion.tex)：関連研究、適用範囲、および 2B/4B/8B 現代的 LLM スケーリング検証計画。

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
