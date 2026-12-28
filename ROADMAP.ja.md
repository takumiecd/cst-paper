# 論文構成・ロードマップ（v0.3 → v1.0）

[English](ROADMAP.md) | 日本語

本資料は `cst-paper` の各節と、`torchcst` の実装および `cst-research` の監査済み実験記録との対応表であり、進行中の 2B / 4B / 8B 現代的 LLM 検証の組み込み枠を定義する。

## リポジトリ間の役割分担

| リポジトリ | 正本の責務 |
|---|---|
| `takumiecd/cst-paper` | 日英バイリンガル LaTeX 原稿（`\bi{EN}{JA}`）、1節1ページ構成、倍精度 CPU 検算（`proofs/check_theory.py`）、出版品質 TikZ 図（`figures/*.tex`）。 |
| `takumiecd/torchcst` | 公開 PyTorch モジュール（`CSTLinear`, `CSTAdam`）、CUDA/Triton スペクトル実装（`nufft_weight_packed`, BF16-IO, 動的 FP8 `E4M3`）、単体・基準テスト。 |
| `takumiecd/cst-research` | 固定実験プロトコル、学習ランナー、SHA256 検証済み結果表・CSV・再現スクリプト。 |

## 原稿構成と監査済み出典マップ（v0.3）

| 頁 / 節 | ファイル | 状態 | 実装・監査出典 |
|---:|---|---|---|
| 1 / 第1節 | `paper/theory.tex` | 完了 | 問題設定・変数数比較表（全結合 $8D^2$ 対 CST $10mD$ 対 狭全結合 $h=5m$）。 |
| 2–7 / 第2–7節 | `representation.tex`, `approximation.tex`, `coordinates.tex`, `width.tex`, `proofs/proof.tex`, `proofs/spectrum.tex` | 完了 | 定理1–2・命題1–3・補題1（`proofs/check_theory.py` で検証）。 |
| 8–13 / 第8–13節 | `geometry.tex`, `penalty.tex`, `transport.tex`, `algorithm.tex`, `scaling.tex`, `response.tex` | 完了 | 命題4–6・アルゴリズム1・$K(D,m)$・二点校正則（`proofs/check_optimizer.py --torchcst` で検証）。 |
| 14 / 第14節 | `paper/spectral_execution.tex` | 監査済み（VRAM・精度）；単体速度はアイドル待ち | 命題7（`check_theory.py`）；`torchcst` PR #192（`f3a592f7`、`sm120_fp8_01`、SM120a GPU テスト 439/439、`sm120_audit_01.json` SHA256 `e22659b9...`）。 |
| 15 / 第15節 | `paper/empirical_calibration.tex` | 完了（監査済み） | `cst-research` `tp26`（`split-ffn-transfer-20261226`）・`tf26`（`split-ffn-thin-fast-20261226`、メタデータ SHA256 `0ec4c56c...`）。 |
| 16 / 第16節 | `paper/empirical_scaling.tex` + `figures/width_transfer.tex` | 完了（監査済み） | `cst-research` `fg26`（`342cd0d4...`）・`fj26`（`a8dc5c1a...`）・`fw26`（`4fea2859...`）・`px26`（`72cdc54e...`）。 |
| 17 / 第17節 | `paper/discussion.tex` | 完了（v0.3） | 関連研究、明示的な適用限界、進行中の大規模検証計画。 |

## v1.0 への組み込み予定枠（進行中 — v0.3 には未記載）

v0.3 には未計測の推測値を一切含めていない。アイドル状態の RTX PRO 6000（SM120a）で監査完了後、以下の3点を組み込んで v1.0 プレプリントへ引き上げる。

1. **SM120a 単体スループット比較表（第14節の補完）**：
   - 出典：`torchcst` `sm120_fp8_wide_audit.py --skip-vram --iters 40`（GPU アイドル `util <= 5%`）。
   - `2048`, `3072`, `4096`, `12288`, `16384` で Dense BF16 対 All-CST BF16-IO 対 All-CST FP8（`retain`/`noretain`）を比較。
2. **新・第17節（`paper/modern_llm_ladder.tex` + `figures/llm_scaling_ladder.tex`）— ゼロからの 2B / 4B / 8B $O(D)$ 対 $O(D^2)$ 現代的全層 CST スケーリング階段**：
   - 出典：`cst-research` `feat/modern-all-cst-llm`（FineWeb-Edu、GPT-2 BPE）。
   - 構造：RoPE + RMSNorm + QK-Norm + GQA + SwiGLU で Attention（$Q,K,V,O$）と FFN（`gate/up/down`）の全射影を CST 化。
   - パネル A（パイロット `D=512, 1024`）：FP8 対 BF16 対 Dense の精度一致と SwiGLU/GQA 転用確認。
   - パネル B（スケーリング階段 `ladder2b`, `ladder4b`, `flagship8b`）：同一トークン数での検証損失と学習パラメータ数の対比により、二乗則 $O(D^2)$ に対する線形則 $O(D)$（`13.5× → 17.6× → 21–24×` 圧縮）を実証。
3. **本命 8B 継続学習と公開重み付録（v1.0）**：
   - 単一 RTX PRO 6000（勾配再計算なし約 `10.7 GiB`）での `flagship8b` 長期学習、標準評価ベンチマーク、公開重みメタデータ。
