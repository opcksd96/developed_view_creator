"""モルワイデ図法の世界地図画像を、正距円筒図法に再投影する。

イースターエッグ機能（UIには出さない）。アップロードされたファイル名に
"mollweide" / "molweide" / "モルワイデ" が含まれているときだけ、
webapp/server.py から呼び出される。

前提: 入力画像はモルワイデ図法の全体図で、2:1 の画角いっぱいに
楕円が内接していること（一般的なモルワイデ世界地図の形式）。
"""

import numpy as np
from PIL import Image


def mollweide_to_equirectangular(im: Image.Image) -> Image.Image:
    """モルワイデ図法の画像を受け取り、正距円筒図法の画像を返す（同サイズ）。"""
    src = np.asarray(im.convert("RGB")).astype(np.float32)
    h, w = src.shape[:2]

    # 出力（正距円筒）の各ピクセルの経緯度
    lon = (np.arange(w, dtype=np.float64) + 0.5) / w * 2.0 * np.pi - np.pi
    lat = np.pi / 2.0 - (np.arange(h, dtype=np.float64) + 0.5) / h * np.pi
    lon2d, lat2d = np.meshgrid(lon, lat)

    # 補助角 θ を Newton 法で解く: 2θ + sin(2θ) = π sin(φ)
    theta = lat2d.copy()
    target = np.pi * np.sin(lat2d)
    for _ in range(10):
        f = 2.0 * theta + np.sin(2.0 * theta) - target
        d = 2.0 + 2.0 * np.cos(2.0 * theta)
        theta -= f / np.maximum(d, 1e-9)
    theta = np.clip(theta, -np.pi / 2.0, np.pi / 2.0)

    # モルワイデ座標を入力画像の正規化座標 [0,1] に変換
    # x = (2√2/π)R λ cosθ, 半幅 2√2R → u = (λ cosθ / π + 1) / 2
    # y = √2 R sinθ,      半高 √2R  → v = (1 - sinθ) / 2
    u = 0.5 + (lon2d * np.cos(theta)) / (2.0 * np.pi)
    v = 0.5 - np.sin(theta) / 2.0

    # バイリニアサンプリング
    sx = np.clip(u * w - 0.5, 0.0, w - 1.0)
    sy = np.clip(v * h - 0.5, 0.0, h - 1.0)
    x0 = np.floor(sx).astype(np.int64)
    y0 = np.floor(sy).astype(np.int64)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    fx = (sx - x0)[..., None]
    fy = (sy - y0)[..., None]

    top = src[y0, x0] * (1.0 - fx) + src[y0, x1] * fx
    bottom = src[y1, x0] * (1.0 - fx) + src[y1, x1] * fx
    out = top * (1.0 - fy) + bottom * fy

    return Image.fromarray(np.clip(out + 0.5, 0, 255).astype(np.uint8), "RGB")


def convert_file_inplace(path: str) -> None:
    """画像ファイルをモルワイデ→正距円筒に変換して上書き保存する。"""
    im = Image.open(path)
    converted = mollweide_to_equirectangular(im)
    converted.save(path)
