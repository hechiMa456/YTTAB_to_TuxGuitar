# video-to-tg

YouTube のギター TAB 動画（またはローカル動画ファイル）から、**TuxGuitar 2.0 でそのまま開いて再生・編集できる `.tg` ファイル（Measure errors 0件保証）** を自動生成する CLI ツールです。

---

## このツールでできること

- **100% ローカル完結・完全無料（OSS）**
  - 有料のクラウド API は一切不要。すべての AI 推論・画像解析が手元の PC 内で完結します。
- **GPU 自動最適化（NVIDIA CUDA / AMD Vulkan + DirectML / CPU）**
  - NVIDIA GPU（RTX シリーズ等）を検出すると自動で **CUDA** バックエンドを使用。
  - AMD GPU（Radeon RX 7600 等）や非 NVIDIA 環境では **Vulkan + DirectML**、GPU なし環境では **CPU** へ自動フォールバックします。
- **TAB 譜の視覚情報を高精度に `.tg` へ変換**
  - フレット番号（0〜24）・弦（1〜6）・正確な音価（全音符〜64分音符・付点・三連符等の連符・休符）・拍子変化
  - 奏法：跨小節タイ・小節内タイ・デッドノート（`X`）・チョーキング（単音／複数／ユニゾン／跨小節維持・ラベル無し時は全音既定）・ハンマリング／プリング（`H/P`）・スライド・スタッカート（和音全音適用）・ビブラート・トレモロピッキング・ブリッジミュート（`P.M.`）・ハーモニクス・（任意で `--include-chords` によりコードネーム）
- **TuxGuitar 2.0 互換を厳密保証**
  - 内蔵バリデータ（[`validator.py`](src/video_to_tg/tg_io/validator.py)）により小節長の過不足や不正タイを自動正規化し、TuxGuitar 2.0 で開いた際の `Measure errors` 0件を保証します。
- **目視レビュー用 HTML レポート（`--debug`）**
  - 各小節の切り出し画像（`debug/measures/bar_XXXX.png`）と認識結果を横並びで比較できる `debug/review.html` を自動生成します。

### 処理の流れ

```mermaid
flowchart LR
    A["YouTube URL / ローカル動画"] --> B["TAB領域・ページ抽出 (OpenCV)"]
    B --> C["小節枠検出 (PP-DocLayoutV3 ONNX)"]
    C --> D["小節OCR (GuitarOCR GGUF / CUDA・Vulkan・CPU)"]
    D --> E["幾何検証 (X/0・弦ズレ・タイ弧・チョーキング・2分ステム)"]
    E --> F["TuxGuitar 2.0 厳密検証 & .tg 出力"]
```

---

## 動作環境

| 項目 | 推奨・要件 |
|---|---|
| OS | Windows 10 / 11（64-bit）※Linux/macOS は CPU または自前 `llama-server` で動作 |
| Python | 3.11 以上（`uv` が自動で取得可能） |
| パッケージ管理 | [`uv`](https://docs.astral.sh/uv/) |
| ストレージ空き容量 | 初回キャッシュ用に約 **3.5 GB**（モデル約 1.7 GB ＋ 推論ランタイム） |
| 再生・編集ソフト | [TuxGuitar 2.0](https://github.com/helge17/tuxguitar/releases) |
| 任意ツール | `ffmpeg`（`--with-sync` で音声抽出・同期データ生成を行う場合のみ必要） |

### GPU バックエンド自動選択と `--parallel` の目安

| GPU 環境 | 自動選択バックエンド | おすすめ `--parallel` |
|---|---|---|
| NVIDIA GPU（VRAM 11GB+：RTX 2080 Ti / 3080 等） | **CUDA**（最速） | `--parallel 4` 〜 `6` |
| NVIDIA GPU（VRAM 8GB：RTX 3060 / 4060 等） | **CUDA** | `--parallel 2` 〜 `3` |
| AMD GPU（VRAM 8GB：Radeon RX 7600 等） | **Vulkan + DirectML** | `--parallel 2` 〜 `3` |
| GPU なし / VRAM 不足時 | **CPU**（自動フォールバック） | `--parallel 1` 〜 `2` |

---

## セットアップ手順（ゼロから実行まで）

### 1. 前提ツールのインストール（Windows / PowerShell）

まだ入っていないツールがあれば、PowerShell でインストールします（すでに導入済みのものはスキップしてください）。

```powershell
# Git と uv（Python 環境管理ツール）をインストール
winget install --id Git.Git -e
winget install --id astral-sh.uv -e
```

インストール後、**PowerShell を一度開き直して** `uv --version` が表示されれば準備完了です。

### 2. リポジトリの取得と依存パッケージのインストール

```powershell
git clone https://github.com/hechiMa456/YouTubeTAB_to_TuxGuitar.git video-to-tg
cd video-to-tg
uv sync --extra dev
```

> [!NOTE]
> 初回実行時のみ、GuitarOCR のモデル（約 1.7 GB）と環境に合った `llama-server`（CUDA または Vulkan）が `~/.cache/video-to-tg/models/` へ進捗バー付きで自動ダウンロードされます。2回目以降はキャッシュから即起動します。

---

## 使い方（クイックスタート）

### 基本：YouTube の TAB 動画から `.tg` を生成

```powershell
# デバッグ確認用 HTML 付きで変換（おすすめ）
uv run video-to-tg "https://youtu.be/a0-QtASVz-k" -o out_song --bpm 165 --debug --parallel 4
```

完了すると `out_song/` に `.tg` ファイルが生成されます。TuxGuitar 2.0 でそのまま開いて再生・編集できます。

### よくある実行パターン

```powershell
# 1. ローカルの動画ファイル（.mp4 / .mkv / .webm）を変換する
uv run video-to-tg "C:\path\to\tab_video.mp4" -o out_local --debug

# 2. 冒頭 0〜45秒だけ切り出して素早くお試し変換する
uv run video-to-tg "https://youtu.be/a0-QtASVz-k" --start 0 --end 45 --bpm 165 -o out_test --debug

# 3. 半音下げチューニングや Drop D を指定する
uv run video-to-tg "https://youtu.be/..." -o out_song --tuning half-step-down --debug

# 4. 音声ファイル（audio.wav）と tg-to-video 互換の sync_points.json も同時に作る
uv run video-to-tg "https://youtu.be/a0-QtASVz-k" -o out_song --bpm 165 --with-sync --debug

# 5. 中間ファイル score_ir.json を手動編集したあと、.tg だけ一瞬で再生成する
uv run video-to-tg --from-ir out_song/score_ir.json -o out_song/edited.tg
```

---

## 出力ファイルの見方

`-o out_song --debug` で実行すると、以下が出力されます：

```text
out_song/
├── <動画タイトル>.tg               # TuxGuitar 2.0 でそのまま開ける TAB 譜ファイル
├── score_ir.json                   # 全小節の中間データ（手直しして --from-ir で再生成可能）
├── sync_points.json                # （--with-sync 指定時）音声同期ポイント
├── audio.wav                       # （--with-sync 指定時）抽出音声
└── debug/
    ├── review.html                 # ブラウザで開ける「元小節画像 vs 認識結果」の並列比較表
    ├── low_confidence_report.md    # 自動補正や要注意小節のサマリー
    ├── raw_observations.json       # VLM の生推論ログ（開発時の2秒リプレイ検証用）
    └── measures/bar_0001.png ...   # 切り出した各小節の画像
```

---

## CLI オプション一覧

| オプション | 既定値 | 説明 |
|---|---|---|
| `source` | なし | YouTube URL またはローカル動画パス（`--from-ir` 利用時は省略可） |
| `-o`, `--output` | `output` | 出力先ディレクトリ（`--from-ir` 利用時は `.tg` ファイルパスも可） |
| `--from-ir <path>` | なし | 既存の `score_ir.json` から `.tg` ファイルのみを高速再生成 |
| `--mode` | `auto` | 動画の進行方式：`auto` / `page`（ページ切替） / `scroll`（連続スクロール） |
| `--roi x,y,w,h` | 自動検出 | TAB 領域の自動検出が外れた場合の手動クロップ座標（px） |
| `--start` / `--end` | 全区間 | 解析対象とする開始秒・終了秒 |
| `--tuning` | `standard` | `standard`, `drop-d`, `half-step-down`, `d-standard`, `dadgad`, または `'D A D G B E'` |
| `--bpm` | `120` | スコアのテンポ BPM（TuxGuitar 側でも後から変更可能） |
| `--parallel <1..8>` | `2` | `llama-server` の同時並列スロット数（VRAM に応じて調整） |
| `--debug` | オフ | 小節画像・`raw_observations.json`・並列比較 `debug/review.html` を保存 |
| `--with-sync` | オフ | `audio.wav` 抽出および `sync_points.json` を同時出力（要 `ffmpeg`） |
| `--include-chords` | オフ | TAB 上部のコードネーム出力を有効化（誤検出防止のため既定オフ） |
| `--max-fret` | `24` | 有効な最大フレット番号（これを超える誤読は警告付きで除外） |
| `--models-dir <dir>` | `~/.cache/video-to-tg/models` | モデル・`llama-server` の保存先ディレクトリ |
| `--cache-dir <dir>` | `~/.cache/video-to-tg` | ダウンロードした動画のキャッシュ先ディレクトリ |
| `--llama-server <path>` | 自動取得 | 任意のカスタム `llama-server` 実行ファイルを指定 |

---

## トラブルシューティング

- **YouTube ダウンロード時に `HTTP Error 403: Forbidden` が出る**
  - YouTube 側の一時的なレート制限や仕様変更で発生することがあります。時間を置いて再実行するか、別途保存したローカル `.mp4` ファイルをそのまま `uv run video-to-tg "video.mp4" -o out_song --debug` で渡してください。
- **TAB の位置がずれて小節が正しく切り出されない**
  - 動画に特殊な装飾・複数段の譜面がある場合、自動検出が外れることがあります。`--roi x,y,w,h` で TAB 6本線の領域を明示指定し、必要に応じて `--mode page` または `--mode scroll` を指定してください。
- **VRAM 不足や起動エラーが出る**
  - `--parallel 1` に下げて再実行してください。GPU での起動に失敗した場合は自動で CPU 推論にフォールバックします。

---

## 開発・テスト・精度改善（コントリビュータ / AI エージェント向け）

本リポジトリは **既存曲へのデグレード（回帰）をゼロに保つ** ためのテストと高速リプレイ検証ツールを備えています。開発・精度改善を行う際は、まず [`AGENTS.md`](AGENTS.md) を参照してください。

```powershell
# ユニットテストの実行
uv run pytest -q

# 既存の --debug 出力を使った2秒リプレイ＆全小節差分チェック（TuxGuitar 2.0 0エラー検証込み）
uv run python scripts/replay_diff.py out_song1 out_song2
```
