# Developed View Creator

## 概要

Developed View Creatorは、切頂二十面体の3Dモデルを2次元の展開図に変換し、Dymaxion投影法を用いて画像処理を行うPythonスクリプトです。このプロジェクトは、複雑な幾何学的形状の可視化と、画像処理パイプラインの理解を深めることを目的としています。

## ファイル構成

- `src/`: ソースコードディレクトリ
  - `main.py`: スクリプトのエントリーポイント。全体の処理フローを制御します。
  - `shape_generator/`: 3D形状生成に関するモジュール。
    - `__init__.py`: `shape_generator` パッケージの初期化ファイル。
    - `data.py`: 形状データを管理する関数群。
    - `modifier.py`: 形状の修正に関する関数群。
  - `plane_arranger/`: 平面展開に関するモジュール。
    - `__init__.py`: `plane_arranger` パッケージの初期化ファイル。
    - その他のPythonファイル: 平面操作に関する関数群。
  - `image_processor/`: 画像処理に関するモジュール。
    - `__init__.py`: `image_processor` パッケージの初期化ファイル。
    - `dymaxion_projector.py`: Dymaxion投影を行う関数。
    - `image_preparator.py`: 画像処理の準備を行う関数。
  - `utils/`: ユーティリティ関数群。
    - `data.py`: データ操作に関するユーティリティ関数。
    - `geometry.py`: 幾何学計算に関するユーティリティ関数。

## 実行方法

1.  必要なライブラリをインストールします。
    ```bash
    pip install numpy Pillow matplotlib japanize_matplotlib
    ```
2.  `main.py` を実行します。
    ```bash
    python src/main.py
    ```

## 補足

- `image_processor/image_preparator.py` 内で、入力画像のパスが指定されています。必要に応じて変更してください。

## 今後の展望

- ユーザーが指定した画像を入力として、展開図にテクスチャマッピングする機能の追加。
- 展開図の形状をより柔軟にカスタマイズできる機能の追加。

## 開発

このプロジェクトに貢献したい方は、GitHubリポジトリにプルリクエストを送ってください。
