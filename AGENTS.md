# AGENTS.md — `video-to-tg` 開発・精度改善ガイド

このリポジトリ（`video-to-tg`）を AI エージェントが読み込んで開発・精度改善を進める際の **絶対制約** と **デグレード（回帰）防止ワークフロー** を定めます。

---

## 1. プロジェクト概要と構成

YouTube / ローカルのギター TAB 動画から、TuxGuitar 2.0 互換の `.tg` ファイルを 100% ローカル・無料で自動生成する CLI パイプラインです。

```text
src/video_to_tg/
├── cli.py                     # Typer CLI エントリポイント
├── pipeline.py                # 全体オーケストレーション
├── media/                     # yt-dlp 動画取得・OpenCV 動画読み込み
├── vision/                    # TAB ROI 検出・ページ抽出・スクロール結合
├── ocr/
│   ├── assets.py              # モデル・llama-server 自動取得（CUDA / Vulkan / CPU）
│   ├── layout_onnx.py         # PP-DocLayoutV3 (ONNX DirectML/CPU) による小節検出
│   ├── llama_engine.py        # GuitarOCR GGUF 推論（CUDA 自動優先 → Vulkan → CPU）
│   ├── symbol_helpers.py      # OpenCV 視覚検証（TAB単段：X/0、ステム、タイ弧、トレモロ、ストローク）
│   ├── bend_detector.py       # OpenCV チョーキング矢印検出（複数矢印・全音既定・1/2判別）
│   ├── bar_number.py          # 印刷小節番号 OCR
│   ├── multi_rest.py          # 複数小節休符・カポ・空TAB判定（both_features.py を再エクスポート）
│   ├── both_features.py       # 五線譜＋TAB ('both'モード) 用 OpenCV 視覚特徴抽出（機能別小関数群）
│   ├── observation_adapter.py # 互換ファサード（実体は ocr/postprocess/ へ委譲）
│   └── postprocess/           # Observation JSON + OpenCV 視覚検証 → ScoreIR パス分割パイプライン
│       ├── context.py         # MeasureOcrInput / MeasureContext / OpenSpanState / PassTraceEntry
│       ├── parser.py          # 音価・エフェクト・弦重複解消・プライマリ声部イベント解析
│       ├── relations.py       # タイ・ハンマリング・スライド・P.M.・let ring・隠れフレット解決
│       ├── tab_passes.py      # TAB単段向け視覚検証・チョーキング・トレモロ・ステム整合パス
│       ├── both_passes.py     # 五線譜＋TAB ('both') 向け視覚検証・重複除去・音価修復パス
│       ├── pipeline.py        # 明示的パス順序レジストリ (MEASURE_PASSES)＋トレース/無効化フック
│       └── multitrack.py      # マルチトラック拍子合意形成・カポ実フレット展開
├── ir/                        # ScoreIR / チューニング / 同期スキーマ
├── tg_io/                     # TuxGuitar 2.0 バイナリ読み書き・バリデータ・サニタイザ
├── rhythm/                    # 音声ビート解析・同期ポイント生成（--with-sync）
└── debug/                     # review.html・低信頼度レポート生成
scripts/
└── replay_diff.py             # 既存曲の高速リプレイ・差分チェック・パストレース (--trace / --disable-pass)
tests/                         # pytest ユニットテスト群
```

---

## 2. 絶対制約（厳守）

1. **100% OSS・無料・ローカル完結**
   - 有料クラウド API や外部スクレイピングは禁止。
2. **マルチ GPU 互換性の維持**
   - NVIDIA GPU（RTX 2080 Ti 等）では自動で `CUDA` バックエンドを使用し、AMD GPU（RX 7600 / VRAM 8GB）や非 NVIDIA 環境では `Vulkan + DirectML`（さらにフォールバックとして CPU）でそのまま動作すること。CUDA 専用依存を必須にしない。
   - VLM のファインチューニング / LoRA や、重複小節の OCR 結果キャッシュは行わない。
3. **100% 汎用アルゴリズム（ハードコード禁止）**
   - 特定曲のタイトル・URL・小節番号・拍番号に対する条件分岐やハードコードは一切禁止。すべての補正は音楽表記・幾何特徴・構造ルールとして汎用実装する。
4. **TuxGuitar 2.0 完全互換**
   - 出力する `.tg` は必ず `validate_score_for_tuxguitar(read_tg(tg_path)) == []`（`Measure errors: 0`）を満たすこと。
   - コードネーム出力はデフォルト無効（`--include-chords` オプトイン）。

---

## 3. デグレード（回帰）防止の必須ワークフロー

**既存の正常な変換結果を壊さず、現在の問題点だけをピンポイントに改善する**ため、OCR 後処理（`symbol_helpers.py` / `bend_detector.py` / `observation_adapter.py` / `tg_io/validator.py` 等）を改修する際は、必ず以下の手順を踏んでください。

### Step 1: 編集前に実データで根本原因を計測する
- 推測で閾値を緩めない。必ず対象小節の `out_*/debug/measures/bar_XXXX.png`、`out_*/debug/raw_observations.json`、`out_*/score_ir.json`、および OpenCV の実測特徴量を確認してから設計する。
- `uv run python scripts/replay_diff.py out_song3 --bars <小節番号> --trace` を使い、**どのパスが小節を書き換えたか**を先に特定する（特定パスの影響を切り分けたい場合は `--disable-pass <pass_name>` で A/B 比較できる）。
- 新規ルールは既存の巨大関数に追記せず、`ocr/postprocess/` の適切なモジュールに独立パス関数として追加し、`pipeline.py` の `MEASURE_PASSES` へ明示登録する。
- 条件は可能な限り狭く厳密に絞る（例：1対1ステム整合が成立している場合のみ適用、拍X座標で局所照合、密集和音のみ対象など）。

### Step 2: 既存曲すべてに対して全小節差分チェックを実行する（必須）
改修後、ローカルにある **すべての既存検証曲ディレクトリ**（例：`out_song1`, `out_song2` など）に対して以下を実行します（VLM 推論をやり直さず約2秒で完了します）：

```powershell
uv run python scripts/replay_diff.py out_song1 out_song2
```

- **確認基準**：
  1. すべての曲で `IR errors: 0 | TG roundtrip errors: 0` であること。
  2. 表示された **すべての変更小節（DIFF）** を1件ずつ確認すること。
  3. **意図しない小節に変化（デグレード）が1件でも出た場合は、そのままコミットせず条件を絞り直すこと。**

### Step 3: 汎用ユニットテストを追加し `pytest` を全通過させる（必須）
- 新規追加・修正した汎用ルールごとに、最小再現ケースを `tests/`（主に `tests/test_guitarocr_adapter.py`）へ追加する。
- 実行コマンド：
  ```powershell
  uv run pytest -q
  ```
- 1件でも失敗があれば修正する（既存テストの期待値を安易に書き換えない）。

### Step 4: 出力の更新とコミット
- すべての差分が正当な改善であることを確認できたら、必要に応じてローカル確認用の出力を更新する：
  ```powershell
  uv run python scripts/replay_diff.py out_song2 --update
  ```
- `out_*`・`*.tg`・`score_ir.json`・動画/モデルバイナリは `.gitignore` 対象のため、リポジトリにはコミットしない。

---

## 4. よく使うコマンド

```powershell
# 環境構築
uv sync --extra dev

# ユニットテスト
uv run pytest -q

# 動画からのフル実行（デバッグ画像・raw_observations.json 保存付き）
uv run video-to-tg "<YouTube URL or local mp4>" -o out_song --debug --parallel 4

# 既存曲に対するリプレイ＆全小節差分チェック（2秒）
uv run python scripts/replay_diff.py out_song1 out_song2 out_song3

# 特定小節の変換結果と発火パス履歴（トレース）を確認
uv run python scripts/replay_diff.py out_song3 --bars 147 215 216 --trace

# 登録済みパス一覧の確認 / 特定パスを無効化して A/B 実験
uv run python scripts/replay_diff.py --list-passes
uv run python scripts/replay_diff.py out_song3 --bars 216 --disable-pass both_visual_x_rescue

# 検証OK後にローカルの .tg / score_ir.json / review.html を更新
uv run python scripts/replay_diff.py out_song3 --update
```

### 参考検証曲（ローカル回帰チェック用）
- Song 1: `https://youtu.be/a0-QtASVz-k`（200小節・カッティング `X`・スタッカート・`1/2` チョーキング・トレモロ等を網羅）
- Song 2: `https://youtu.be/UQUXI68p2Lw`（221小節・開放弦 `0` vs `X`・複数ユニゾンチョーキング・三連符・跨小節和音タイ・2分音符ステム等を網羅）
- Song 3: `https://youtu.be/fl7fIwfLc7k`（234小節・2トラック・`both` モード・カポ・リピート展開・変拍子・波線ストローク・`PH <N>`・複付点・16分2桁オクターブ＋`X` を網羅）
