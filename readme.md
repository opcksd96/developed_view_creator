# HISTORICA - The Map Unfolder (Developed View Creator)

地球儀（世界地図）やプラネタリウム（全天星図）を、正多面体・切頂二十面体・舟型円錐投影（Gores）などの **2次元ペーパークラフト展開図** へ投影・生成する Python アプリケーションです。

FastAPI ベースの Web UI（スタンドアロン起動ランチャーおよび PyInstaller 配布対応）と、コマンドライン実行（CLI）の両方を備えています。

---

## 主な機能

- **2つの入力モード**
  - **地球儀モード (`globe`)**: 正距円筒図法の地図画像（ユーザーアップロード、またはデフォルトの世界地図）を展開図へバックワード投影します。
  - **プラネタリウムモード (`stars`)**: Hipparcos 恒星カタログと星座線データから、展開図上へ直接ベクタ投影を行います。四季の星座・黄道12星座・夏の大三角・冬のダイヤモンド・北天周極・南十字星・全天21個の一等星など **10種類の天文プリセット** を収録しています。
- **対応する幾何学形状（8種類）**
  - 切頂二十面体（サッカーボール / `truncated_icosahedron`）
  - 舟型円錐投影（12分割 / `gores`）
  - 正四面体（`tetrahedron`）
  - 正六面体（`cube`）
  - 直方体（`parallelepiped`）
  - 正八面体（`octahedron`）
  - 正十二面体（`dodecahedron`）
  - 正二十面体（Dymaxion / `icosahedron`）
- **展開配置アルゴリズム（3種類）**
  - ペパクラ制限・基本形 (`canonical`)
  - 幅優先探索 (`bfs`)
  - ランダムウォーク (`random_walk`)
- **インタラクティブな位置調整と装飾**
  - 正距円筒図法プレビュー上で中心経度 (`ΔLon`)・中心緯度 (`ΔLat`) を調整可能
  - 緯経線グリッド表示、恒星等級制限、恒星名・星座名ラベル、天地反転、シート装飾（タイトル・縮尺・凡例）に対応
- **印刷対応エクスポート**
  - マスター画像を可逆 PNG で生成し、**高画質 JPG** または **A4横（297×210mm・余白5mm・可逆圧縮）印刷対応 PDF** としてオンデマンドダウンロード可能です。

---

## ディレクトリ構成

```text
developed_view_creator/
├── app_main.py              # スタンドアロン起動ランチャー（空きポート検出＋ブラウザ自動起動）
├── HISTORICA.spec           # PyInstaller ビルド定義ファイル
├── run_webapp.bat           # Windows 向け Web アプリ起動バッチ
├── requirements.txt         # 基本依存パッケージ
├── pyproject.toml           # Ruff 等のプロジェクト設定
├── data/
│   ├── geometry/            # 各立体形状の頂点・面定義 JSON（8形状）
│   └── stars/               # 星表・星座線マスターデータ（Git 管理外）
├── input/                   # デフォルト地図画像等のローカル入力アセット（Git 管理外）
├── scripts/
│   └── extract_geometry.py  # 形状データ JSON 生成スクリプト
├── src/
│   ├── main.py              # CLI エントリーポイント
│   ├── pipeline_runner.py   # Web アプリ向け統合投影パイプライン
│   ├── projection/          # 展開配置・変換行列・ダイマクション/ベクタ星図投影・シート装飾
│   ├── shape_generator/     # 多面体・舟型(Gores)の幾何生成および JSON ローダー
│   ├── plane_arranger/      # 2D 平面展開・接続グラフ計算
│   ├── image_processor/     # 画像前処理・座標変換・投影補助
│   ├── globe_shape_data/    # 球面形状データモデル
│   └── utils/               # 星表ローダー・星座/恒星名・プリセット・A4横 PDF 出力
├── tests/                   # ユニットテスト・結合テスト群
└── webapp/
    ├── server.py            # FastAPI バックエンドサーバー
    └── static/              # フロントエンド (HTML / CSS / JS)
```

---

## セットアップ

### 1. 動作環境・依存パッケージ
Python 3.12 環境を推奨します。

```bash
pip install -r requirements.txt
pip install fastapi uvicorn python-multipart pillow
```

### 2. ローカル専用データ（`data/stars/`, `input/`）
大容量データおよび外部配布アセットは Git 管理外のため、アプリ実行前に以下を配置してください。

- `data/stars/hip_main.dat` — Hipparcos 恒星カタログ（プラネタリウムモードで使用）
- `data/stars/constellationship.fab` — 星座線定義データ（プラネタリウムモードで使用）
- `input/publicdomainq-0021614hdq.jpg.pagespeed.ce.9U8YWjFlYY.jpg` — デフォルト世界地図画像（地球儀モードで未アップロード時に使用）

---

## 実行方法

### Web アプリケーションとして起動（推奨）

**ランチャーから起動（ブラウザ自動オープン）:**
```bash
python app_main.py
```

**Windows バッチから起動:**
```bat
run_webapp.bat
```
または直接サーバーを起動し、ブラウザで `http://localhost:8000/` を開きます。
```bash
python webapp/server.py
```

### CLI から実行

```bash
python src/main.py --shape truncated_icosahedron --size 2000 --output ./output/output.png
```

主なオプション:
- `--input`, `-i`: 入力画像パス
- `--output`, `-o`: 出力画像パス
- `--shape`: 形状 (`tetrahedron`, `cube`, `octahedron`, `dodecahedron`, `icosahedron`, `truncated_icosahedron`)
- `--size`, `-s`: 出力幅ピクセル数（既定: `2000`）
- `--projection`: 入力投影法 (`equirectangular` / `mercator`)
- `--border-width`, `--border-color`, `--bg-color`, `--no-tabs`: 境界線・背景色・のりしろの制御

---

## スタンドアロン実行ファイルのビルド

PyInstaller を用いて `HISTORICA.spec` から Windows 向け配布パッケージをビルドできます。

```bash
pyinstaller HISTORICA.spec
```

ビルド成果物は `dist/HISTORICA/` に出力されます。

---

## テスト

`pytest` が導入された環境でテストスイートを実行できます。

```bash
pytest
```
