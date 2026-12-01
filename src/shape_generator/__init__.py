'''
このモジュールでは、正二十面体の頂点と面の構成情報から、
切頂二十面体の頂点座標と、面の構成情報を作成する機能を提供します。
具体的には、以下の関数群が入っています。
このファイルに入ってるもの。

generate_truncated_icosahedron() : 切頂二十面体の頂点と面を生成する関数。
calculate_face_centers() : 面の中心を計算する関数。
is_valid_polygon() : 多角形が有効かどうかをチェックする関数。
find_polygons() : 多角形の面を検出する関数。
'''
import numpy as np

from .core import generate_shape, generate_truncated_icosahedron

__all__ = [
    'generate_truncated_icosahedron',
    'generate_shape'
]

if __name__ == '__main__':
    vertices, faces = generate_truncated_icosahedron()
