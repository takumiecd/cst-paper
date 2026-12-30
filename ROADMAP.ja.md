# 論文構成・ロードマップ（v0.3 → v1.0）

[English](ROADMAP.md) | 日本語

本資料は `cst-paper` の各節と、`torchcst` の実装および `cst-research` の監査済み実験記録との対応表であり、進行中の 2B / 4B / 8B 現代的 LLM 検証の組み込み枠を定義する。

## リポジトリ間の役割分担

| リポジトリ | 正本の責務 |
|---|---|
| `takumiecd/cst-paper` | 日英バイリンガル LaTeX 原稿（`\bi{EN}{JA}`）、1節1ページ構成、倍精度 CPU 検算（`proofs/check_theory.py`）、出版品質 TikZ 図（`figures/*.tex`）。 |
| `takumiecd/torchcst` | 公開 PyTorch モジュール（`CSTLinear`, `CSTAdam`）、CUDA/Triton スペクトル実装（`nufft_weight_packed`, BF16-IO, 動的 FP8 `E4M3`）、単体・基準テスト。 |
| `takumiecd/cst-research` | 固定実験プロトコル、学習ランナー、SHA256 検証済み結果表・CSV・再現スクリプト。 |

## 原稿構成と監査済み出典マップ（v0.3・20頁）

| 頁 / 節 | ファイル | 状態 | 実装・監査出典 |
|---:|---|---|---|
| 1 / 第1節 | `paper/theory.tex` | 完了 | 問題設定・変数数比較表（全結合 $8D^2$ 対 CST $10mD$ 対 狭全結合 $h=5m$）。 |
| 2–7 / 第2–7節 | `representation.tex`, `approximation.tex`, `coordinates.tex`, `width.tex`, `proofs/proof.tex`, `proofs/spectrum.tex` | 完了 | 定理1–2・命題1–3・補題1（`proofs/check_theory.py` で検証）。 |
| 8–13 / 第8–13節 | `geometry.tex`, `penalty.tex`, `transport.tex`, `algorithm.tex`, `scaling.tex`, `response.tex` | 完了 | 命題4–6・アルゴリズム1・$K(D,m)$・二点校正則（`proofs/check_optimizer.py --torchcst` で検証）。 |
| 14 / 第14節 | `paper/density_law.tex` | 完了（監査済み） | 命題7（`check_theory.py`）；`cst-research` `9557b4e`（`eta_calibration_fanin_d512_4096.json` SHA256 `adfb9ae9...`、RTX 6000 Ada）。 |
| 15 / 第15節 | `paper/spectral_execution.tex` | 監査済み（SM120a+SM89 メモリ/精度・SM89 速度・8B 速度逆転）；SM120a 速度はアイドル待ち | 命題8（`check_theory.py`）；`torchcst` PR #192（`f3a592f7`、`sm120_audit_01` `e22659b9...`、`sm89_clean_audit_01` `f542ad91...`、`8b_all_mb16` `ed529492...`）。 |
| 16 / 第16節 | `paper/empirical_calibration.tex` | 完了（監査済み） | `cst-research` `tp26`・`tf26`（メタデータ SHA256 `0ec4c56c...`）。 |
| 17 / 第17節 | `paper/empirical_scaling.tex` + `figures/width_transfer.tex` | 完了（監査済み） | `cst-research` `fg26`（`342cd0d4...`）・`fj26`（`a8dc5c1a...`）・`fw26`（`4fea2859...`）・`px26`（`72cdc54e...`）。 |
| 18 / 第18節 | `paper/empirical_modern_llm.tex` | 完了（パイロット＋ペナルティ U 曲線＋$D=1024$ GQA 転用監査済み） | `cst-research` `feat/modern-all-cst-llm`：`p512` 100M（`6c32eefe...`, `cc77c1a2...`）、`opt6_pen005`（`02224f16...`）、`opt7_pen000`（`87d15217...`）、`p1024_all_bestpen`（`3cedd4d5...`）、FineWeb-Edu `0e0d2d75...`。 |
| 19–20 / 第19節＋参考文献 | `paper/discussion.tex` + `paper/references.bib` | 完了（v0.3、参考文献20件） | 関連研究（Monarch, ACDC, DCLS, LoRA, GaLore, $\mu$P, QuaRot, AdaShift, RAdam）、適用範囲、参考文献一覧。 |

## v1.0 への組み込み予定枠（進行中 — v0.3 には未記載）

v0.3 には未計測の推測値を一切含めていない。占有 RTX 6000 Ada / アイドル RTX PRO 6000 での監査完了後、以下を組み込んで v1.0 arXiv プレプリントへ引き上げる。

1. **自由変数なし `lr_rule=density` 転用検証（$D=512, 1024$ GQA — 第18節の更新）**：
   - 現在、占有 RTX 6000 Ada で実行中（`ada_density_verify`、FineWeb-Edu、`packed_retain_fp8`、$D=1024$ GQA で `5.85×` バックボーン圧縮）。
2. **新・第19節（`paper/modern_llm_ladder.tex` + `figures/llm_scaling_ladder.tex`）— ゼロからの 2B / 4B / 8B $O(D)$ 対 $O(D^2)$ 現代的全層 CST スケーリング階段**：
   - 出典：`cst-research` `feat/modern-all-cst-llm`（`ladder2b`, `ladder4b`, `flagship8b`、FineWeb-Edu GPT-2 BPE）。
   - 同一トークン数での検証損失と学習パラメータ数の対比により、二乗則 $O(D^2)$ に対する線形則 $O(D)$（`11.7× → 16.0× → 23.2×` 圧縮）を実証。
3. **SM120a 単体スループット比較表（第15節補完）と本命 8B 継続学習・公開重み付録（v1.0）**：
   - アイドル RTX PRO 6000（`util <= 5%`）での `2048`–`16384` 単体速度比較、`flagship8b` 長期学習、標準評価ベンチマーク、公開重みメタデータ。
