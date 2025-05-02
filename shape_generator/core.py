'''
このファイルには、正二十面体の頂点データと面のデータから、
切頂二十面体の頂点データと面のデータを作成する関数群が入っています。
'''

import numpy as np
from icosphere import icosahedron
from scipy.spatial import distance_matrix
from itertools import permutations
import numpy_indexed as npi

from shape_generator import modifier

def calculate_face_centers(vertices, faces):
    """
    面の中心を計算します。

    Args:
    vertices (np.ndarray): 頂点の座標リスト。各行が1つの頂点のx, y, z座標を表します。
    faces (list): 面のリスト。各要素は、面を構成する頂点のインデックスのリストです。

    Returns:
    list: 各面の中心座標のリスト。各要素は、1つの面の中心のx, y, z座標を表すnumpy配列です。
    """
    # 各面について、その面を構成する頂点の座標の平均を計算し、それを面の中心とします。
    return [np.mean([vertices[v] for v in face], axis=0) for face in faces]


def is_valid_polygon(polygon_indices, vertices, dist_matrix, num_sides):
    """
    与えられた頂点インデックスのリストが、指定された辺の数を持つ有効な多角形を形成するかどうかをチェックします。

    Args:
    polygon_indices (list): 多角形を構成する頂点のインデックスのリスト。
    vertices (np.ndarray): 頂点の座標リスト。各行が1つの頂点のx, y, z座標を表します。
    dist_matrix (np.ndarray): 頂点間の距離行列。dist_matrix[i, j] は頂点 i と頂点 j の間の距離を表します。
    num_sides (int): 多角形の辺の数。

    Returns:
    bool: 多角形が有効な場合True、そうでない場合False。
    """
    # 多角形の頂点座標を取得
    polygon_vertices = [vertices[i] for i in polygon_indices]

    # 最小距離を事前に計算（dist_matrixから非ゼロの最小値）
    min_distance = np.min(dist_matrix[dist_matrix > 0])

    # エッジの長さをチェック
    for i in range(num_sides):
        j = (i + 1) % num_sides  # 最後の頂点から最初の頂点へのエッジを考慮
        distance = dist_matrix[polygon_indices[i], polygon_indices[j]]
        if not np.isclose(distance, min_distance, rtol=1e-5):
            return False

    # 角度をチェック - より効率的な方法でベクトル計算
    vectors = [np.array(polygon_vertices[(i+1) % num_sides]) - np.array(polygon_vertices[i]) for i in range(num_sides)]
    norms = [np.linalg.norm(v) for v in vectors]

    # 最初の内積コサイン値を基準として使用
    first_cos = np.inner(vectors[0], vectors[1]) / (norms[0] * norms[1])

    # 残りの内積コサイン値を比較
    for i in range(1, num_sides-1):
        cos_angle = np.inner(vectors[i], vectors[(i+1) % num_sides]) / (norms[i] * norms[(i+1) % num_sides])
        if not np.isclose(cos_angle, first_cos, rtol=1e-5):
            return False

    return True


def find_polygons(reference_points, new_vertices, dist_matrix, num_sides):
    """
    指定された参照点に基づいて、多角形の面を検出します。

    Args:
    reference_points (np.ndarray): 参照点の配列。
    new_vertices (np.ndarray): 新しい頂点の配列。
    dist_matrix (np.ndarray): 距離行列。
    num_sides (int): 多角形の辺の数。

    Returns:
    list: 多角形を形成する頂点のリストのリスト。
    """
    # 各頂点間の距離を計算する。
    distance_matrix = [[np.linalg.norm(a - b) for b in new_vertices] for a in reference_points]

    # 辺の長さが最小のものを選択する。
    min_distance_indices = np.where(np.isclose(distance_matrix, np.min(distance_matrix)))

    # 最小の距離を持つ頂点ペアを取得する(つまり面を形成する辺の集合を作る)。
    faces_matrix = npi.group_by(min_distance_indices[0]).split(min_distance_indices[1]) # type: ignore

    # faces_matrix をただのリストとして扱い、最初の要素（整数）に基づいてソートする。
    faces_matrix = sorted(faces_matrix, key=lambda x: x[0])
    # print(pd.DataFrame(faces_matrix))

    # 多面体を形成する頂点をリストとして、リストのリストを作成する。
    polygons = []

    for face in faces_matrix:
        # 多角形の頂点を多角形を形成する辺の順序にソートする。
        # 可能性のある順序をすべて取得する。
        for polygon in permutations(face):

            # もしすべての辺の長さが、同じ長さなら、多角形の一辺の可能性がある。
            if is_valid_polygon(polygon, new_vertices, dist_matrix, num_sides):
                polygons.append(list(polygon))
                break

    return polygons


def generate_truncated_icosahedron_core():
    """
    切頂二十面体の頂点と面を生成します。

    Returns:
    tuple: 頂点のリストと面のリストのタプル。
    """

    # 正二十面体の頂点と面を取得
    vertices, faces = icosahedron()

    # 切頂二十面体の頂点を生成
    new_vertices = []
    for face in faces:
        for i in range(3):
            v1 = vertices[face[i]]
            v2 = vertices[face[(i + 1) % 3]]
            new_vertices.extend([(v1 + 2 * v2) / 3, (2 * v1 + v2) / 3])
            new_vertices = np.unique(new_vertices, axis=0).tolist()  # type: ignore # 重複を削除

    # 頂点間の距離行列を計算
    dist_matrix = distance_matrix(new_vertices, new_vertices)

    # 正五角形と正六角形の面を検出
    polygons_pentagon = find_polygons(vertices, new_vertices, dist_matrix, 5)
    polygons_hexagon = find_polygons(
        calculate_face_centers(vertices, faces), new_vertices, dist_matrix, 6
    )

    # 全ての面を結合
    polygons = polygons_pentagon + polygons_hexagon

    # 面0の中心を南極点に合わせて回転させる。
    rotated_vertices, polygons = modifier.rotate_to_south_pole(new_vertices, polygons)

    # 頂点座標を正規化する。
    rotated_vertices = [(np.array(v) / np.linalg.norm(np.array(v))).tolist() for v in rotated_vertices]
    
    return rotated_vertices, polygons