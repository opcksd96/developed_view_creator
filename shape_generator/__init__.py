'''
このモジュールでは、正二十面体の頂点と面の構成情報から、
切頂二十面体の頂点座標と、面の構成情報を作成する機能を提供します。
具体的には、以下の関数群が入っています。
このファイルに入ってるもの。

generate_truncated_icosahedron_core() : 切頂二十面体の頂点と面を生成する関数。
calculate_face_centers() : 面の中心を計算する関数。
is_valid_polygon() : 多角形が有効かどうかをチェックする関数。
find_polygons() : 多角形の面を検出する関数。
'''
import numpy as np

from shape_generator.core import calculate_face_centers, generate_truncated_icosahedron_core
from shape_generator.modifier import calculate_planar_normal_vectors, calculate_plane_equations_d
from shape_generator.data import create_globe_shape_data  # noqa: F401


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


def generate_truncated_icosahedron():
    # 切頂二十面体を生成
    vertices, faces = generate_truncated_icosahedron_core()
    print(f'{vertices=}')

    print('切頂二十面体の頂点の数:', len(vertices))
    print('切頂二十面体の面の数:', len(faces))
    if len(vertices) == 60 and len(faces) == 32:
        print("切頂二十面体が生成されました。")

    # 面の中心を計算する
    centers = calculate_face_centers(vertices, faces)
    print('面の中心の数:', len(centers))
    if len(centers) == 32:
        print("面の中心が計算されました。")

    # 面の法線ベクトルを計算する
    planar_normal_vectors = calculate_planar_normal_vectors(vertices, faces)
    print('面の法線ベクトルの数:', len(planar_normal_vectors))
    if len(planar_normal_vectors) == 32:
        print("面の法線ベクトルが計算されました。")

    # 平面方程式のdを計算する
    plane_equations_d = calculate_plane_equations_d(vertices, faces, planar_normal_vectors)
    print('平面方程式のdの数:', len(plane_equations_d))
    if len(plane_equations_d) == 32:
        print("平面方程式のdが計算されました。")

    return vertices, faces, centers, planar_normal_vectors, plane_equations_d

