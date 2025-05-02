import numpy as np


### ! 削除予定
### TODO: 単一の平面を受け取るように改修
def calculate_face_centers(vertices, faces):
    """
    面の中心座標を計算します。

    Args:
    vertices (np.ndarray): 頂点の座標リスト。各行が1つの頂点のx, y, z座標を表します。
    faces (list): 面のリスト。各要素は、面を構成する頂点のインデックスのリストです。

    Returns:
    list: 各面の中心座標のリスト。各要素は、1つの面の中心のx, y, z座標を表すnumpy配列です。
    """
    # 各面について、その面を構成する頂点の座標の平均を計算し、それを面の中心とします。
    return [np.mean([vertices[v] for v in face], axis=0) for face in faces]

### ! 削除予定
### TODO: 単一の平面を受け取るように改修
def calculate_planar_normal_vectors(vertices, polygons):
    """
    平面方程式を計算して、各係数(a, b, c, d)を計算します。

    Args:
    vertices (np.ndarray): 頂点の座標リスト。
    polygons (list): 面のリスト。各要素は、面を構成する頂点のインデックスのリストです。

    Returns:
    list: 各面の法線ベクトルのリスト。
    """
    planar_normal_vectors = []
    for face in polygons:
        # 面の頂点座標を取得
        vertices_face = [vertices[i] for i in face]

        # 法線ベクトルを計算 (最初の3つの頂点を使用)
        v1 = np.array(vertices_face[0]) - np.array(vertices_face[1])
        v2 = np.array(vertices_face[2]) - np.array(vertices_face[1])
        normal_vector = np.cross(v1, v2)
        planar_normal_vectors.append(normal_vector)

    return planar_normal_vectors


### ! 削除予定
### TODO: 単一の平面を受け取るように改修
def calculate_plane_equations_d(vertices, polygons, planar_normal_vectors):
    """
    各面の平面方程式のdを計算します。

    Args:
    vertices (np.ndarray): 頂点の座標リスト。
    polygons (list): 面のリスト。
    planar_normal_vectors (list): 各面の法線ベクトルのリスト。

    Returns:
    list: 各面の平面方程式のdの値のリスト。
    """
    plane_equations_d = []
    for i, face in enumerate(polygons):
        # 面の頂点座標を取得
        vertices_face = [vertices[i] for i in face]

        # 平面方程式のdを計算
        plane_equations_d.append(np.dot(vertices_face[0], planar_normal_vectors[i]))

    return plane_equations_d


def solve_rotation_matrix_equation(source_vector, target_vector):
    """
    source_vector を target_vector に回転移動する回転行列を、
    行列方程式を解いて計算する関数。
    """
    # source_vector と target_vector を正規化
    source_vector = source_vector / np.linalg.norm(source_vector)
    target_vector = target_vector / np.linalg.norm(target_vector)

    # 回転軸を計算
    rotation_axis = np.cross(source_vector, target_vector)
    rotation_axis = rotation_axis / np.linalg.norm(rotation_axis)

    # 回転角を計算 (回転軸と source_vector, target_vector の内積から)
    rotation_angle = np.arccos(np.dot(source_vector, target_vector))

    # 回転行列を計算 (回転軸と回転角から)
    a = rotation_angle
    x, y, z = rotation_axis
    rotation_matrix = np.array([
        [np.cos(a) + (1 - np.cos(a)) * x**2, (1 - np.cos(a)) * x * y - np.sin(a) * z, (1 - np.cos(a)) * x * z + np.sin(a) * y],
        [(1 - np.cos(a)) * x * y + np.sin(a) * z, np.cos(a) + (1 - np.cos(a)) * y**2, (1 - np.cos(a)) * y * z - np.sin(a) * x],
        [(1 - np.cos(a)) * x * z - np.sin(a) * y, (1 - np.cos(a)) * y * z + np.sin(a) * x, np.cos(a) + (1 - np.cos(a)) * z**2],
    ])

    return rotation_matrix


