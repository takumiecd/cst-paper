# Split Fourier による広い中間層の表現と CSTAdam による学習

**石田 匠** · 理論編 草稿 v0.2 · [English](README.md)

[日本語 PDF](pdf/cst-ja.pdf) · [英語 PDF](pdf/cst.pdf) · [引用情報](CITATION.cff) · [レビュー記録](REVIEW.ja.md)

学習変数の数を固定したとき、フィードフォワードネットワークの中間層をどれだけ広く保てるか。
Split Fourier の各 Atom は符号付き振幅と両軸の中心・角度を持つ。
各射影に $mD$ 個を使えば、中間幅 $4D$ のブロックを $10mD$ 個の学習変数で表せる。
同じ変数数のバイアスなし全結合ブロックの中間幅は $5m$ となる。

CSTAdam は重み空間での各 Atom の変位にコストを課し、更新後に一次モーメントを変換する。局所的な恒等式と、幅を変えても同じ校正を使うための仮定を分けて示す。

## 読み方

- [第1–2節](paper/representation.tex) で表現を定義し、連続的な中心から個々の行列要素を再現する。
- [第3節](paper/approximation.tex) で幅に比例する個数の Atom で近似できる十分条件を示す。
- [第4節](paper/coordinates.tex) で中心の小数部分を揃えたり角度をゼロに固定したりすると、厳密な再現に必要な項数が増える例を示す。
- [第5–7節](paper/width.tex) で、ガウス入力の下で中間幅を狭めると近似に限界が生じる例を構成する。[証明](proofs/proof.tex) と [スペクトルの補題](proofs/spectrum.tex) を参照。
- [第8節](paper/geometry.tex) と [第9節](paper/penalty.tex) では Atom の局所計量から CSTAdam の更新を導き、Atom 間の相互作用を省く影響を評価する。
- [第10節](paper/transport.tex) と [第11節](paper/algorithm.tex) は一次モーメント輸送と実際の更新順序を扱う。
- [第12節](paper/scaling.tex) と [第13節](paper/response.tex) は $K=\eta\lambda$ と初回出力の応答から学習率と正則化を決める手順を示す。
- [第14節](paper/discussion.tex) で関連研究、適用範囲、実験で検証する問いを整理する。

独立レビュー前の草稿であり、学習に必要な最小 Atom 数は未確定で、実験結果は含まない。
実装は [torchcst](https://github.com/takumiecd/torchcst)、実験は [cst-research](https://github.com/takumiecd/cst-research) で管理する。

## 再現方法

リポジトリのルートで実行する。PDF 生成には LuaLaTeX、latexmk、BibTeX、Libertinus、原ノ味フォント、LuaTeX-ja、TikZ（TeX Live 2025）を使用した。数値検算には Python 3.11 と PyTorch 2.13 の CPU を使用した。

~~~sh
make pdf
make check
~~~

同梱 PDF は草稿の保存版で、再生成した PDF は `output/pdf/` に入る。
共通の [原稿](paper/theory.tex)、[図](figures/)、[文献](paper/references.bib) を編集する。
`\bi{英語}{日本語}` の第1引数を正本とする。入口は [main.tex](paper/main.tex) と [main-ja.tex](paper/main-ja.tex)。

任意の参照照合には [torchcst の e5805484](https://github.com/takumiecd/torchcst/tree/e5805484733e931bb4ea7bc9351a104a13d392b4) を使う。パスはそのソースの場所に合わせる。

~~~sh
CUDA_VISIBLE_DEVICES='' PYTHONPATH=../torchcst/src python3 proofs/check_theory.py --torchcst
~~~

出発点は torchcst 内のローカル草稿 `ca1cf57585ac6882f652e17144db9e5dbfd6b3f8` である。このリポジトリだけで原稿を生成できる。
