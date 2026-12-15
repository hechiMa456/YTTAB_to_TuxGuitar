# video-to-tg

YouTube のギターTAB動画（またはローカル動画）から、**TuxGuitar 2.0 で直接開いて編集できる `.tg` ファイル（Measure errors 0件保証）**を自動生成する Python 製 CLI ツールです。

## 主な特徴
- **100% オープンソース・完全無料**：クラウド Vision API 不要、すべてローカル完結。
- **GuitarOCR 学習済みモデル一本化 × AMD Radeon RX 7600（8GB VRAM）ネイティブ動作（CUDA非依存）**：
  - 小節枠検出：`Flurry-L/guitarOCR` `auxiliary-layout.onnx`（PP-DocLayoutV3、`onnxruntime-directml`）
  - 小節 OCR：`Flurry-L/guitarOCR` `score_ocr` GGUF（1.59 GB）を公式 `ggml-org/llama.cpp` **Windows Vulkan 版** で GPU 推論（CPU 自動フォールバック付）
  - 初回実行時に `~/.cache/video-to-tg/models/` へ進捗表示付きで自動ダウンロード＆キャッシュ（2回目以降は完全オフライン即起動）。
- **視覚100%の音価＆フルマッピング**：数字・弦（1〜6）・正確な音価（全〜64分・付点・連符・休符）・拍子・基本奏法（跨小節タイ・H/P・スライド・チョーキング・デッドノート `X`・`P.M.`・ビブラート・ハーモニクス等）・コードネームを `.tg` へ直接変換。
- **TuxGuitar 2.0 厳密バリデータ内蔵**：[validator.py](src/video_to_tg/tg_io/validator.py) により小節音価超過/不足・不正タイを自動正規化し、TuxGuitar 2.0 起動時の `Measure errors` 0件を保証。
- **並列デバッグ確認レポート（`--debug`）**：`debug/measures/bar_XXXX.png` と `debug/review.html`（元小節画像 vs 認識TAB・音価の並列比較表）を出力。

## セットアップ

必要ツール：`Python 3.11+`、`uv`（`--with-sync` 利用時は `ffmpeg` も必要）

```bash
cd C:\SoloDev\video-to-tg
uv sync --extra dev
```

## 使い方

```bash
# YouTube URL から TuxGuitar 2.0 .tg を生成（初回のみモデル約1.7GBを自動キャッシュ）
uv run video-to-tg "https://youtu.be/a0-QtASVz-k" -o out_song --bpm 165 --debug

# 区間指定で素早く精度テスト（例：冒頭 0〜45秒のみ）
uv run video-to-tg "https://youtu.be/a0-QtASVz-k" --start 0 --end 45 --bpm 165 -o out_test --debug

# 音声抽出＆ tg-to-video 互換 sync_points.json も同時出力する場合
uv run video-to-tg "https://youtu.be/a0-QtASVz-k" -o out_song --bpm 165 --with-sync --debug

# 中間表現 score_ir.json 手直し後の .tg 高速再生成
uv run video-to-tg --from-ir out_song/score_ir.json -o out_song/edited.tg
```

### CLI オプション一覧
- `--mode auto|page|scroll`：進行方式の自動判定または手動指定
- `--roi x,y,w,h`：TAB 領域の自動検出が外れた場合の手動クロップ指定
- `--start / --end`：解析区間の開始・終了秒
- `--tuning`：`standard`（既定）、`drop-d`、`half-step-down`、`d-standard`、`dadgad`、または `'D A D G B E'`
- `--bpm`：スコアのテンポ BPM（既定 `120`；TuxGuitar 側でも1箇所で変更可能）
- `--with-sync`：`audio.wav` 抽出および `tg-to-video` 互換 `sync_points.json` を同時出力
- `--debug`：各小節切り出し画像（`debug/measures/`）と並列比較 HTML（`debug/review.html`）を出力
- `--models-dir <dir>`：GuitarOCR モデル・`llama.cpp` の保存先変更（既定 `~/.cache/video-to-tg/models/`）
- `--parallel <1..4>`：`llama-server` の並列スロット数（既定 `2`）
- `--from-ir score_ir.json`：中間 JSON から `.tg` のみ高速再生成

## テスト

```bash
uv run pytest -v
```
