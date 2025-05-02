'''

'''
import numpy as np
import pandas as pd

from plane_arranger import compute_transformation_matrices, calculate_coordinates


def rotate_to_south_pole(vertices, polygons):
    """
    面のインデックス0番の中心座標を疑似球体の南極に回転移動する。

    Args:
        vertices: 頂点座標のリスト。
        polygons: 面のインデックスリストのリスト。

    Returns:
        rotated_face_data: 回転後の面のデータを含む辞書。
    """
    # 切頂二十面体の面のインデックス0番の座標を取得
    indices_0 = polygons[0]
    # print(f'{indices_0=}')
    # 対応する頂点の座標のリストを取得
    coordinates_0 = [{'index': index, 'x': vertices[index][0], 'y': vertices[index][1], 'z': vertices[index][2]} for index in indices_0]
    coordinates_0_df = pd.DataFrame(coordinates_0)
    # print(coordinates_0_df)

    # 面0の中心座標を取得
    center_0 = [coordinates_0_df['x'].mean(), coordinates_0_df['y'].mean(), coordinates_0_df['z'].mean()]
    print(f'{center_0=}')
    
    # 疑似球体の半径を計算
    r = np.linalg.norm(center_0)

    # 南極の座標 (0, 0, -r) を定義 (r は疑似球体の半径)
    south_pole = np.array([0.0, 0.0, -r])  # 計算した半径を使用

    # 面の中心と頂点0までの距離xを求める。
    vertex_0 = vertices[0]

    # 頂点0の座標を(x, 0, -r)に指定して、座標を決定する。
    # vertex_0_sp = [x, 0 -r]

    # development_dataのフォーマットの形で、データを格納する。(ただし、z座標は落とす。)
    development_data = {}
    for face_index, polygon in enumerate(polygons):
        development_data[face_index] = {
                'coordinates': [
                    [index, 0.0, 0.0] for index in polygon
                ],
                'center': [0.0, 0.0]
            }
    
    # 頂点0の座標を改めて指定。
    # print(f'{vertex_0=}')
    # print(f'{center_0=}')
    # print(f'{development_data=}')
    face_data = development_data[0]
    face_data['coordinates'][0][1] = np.linalg.norm(np.array(vertex_0) - np.array(center_0))
    
    # ほかの頂点の座標を計算する。
    face_data = calculate_coordinates(face_data, rotation_angle=2*np.pi/5)
    
    # face_data['coordinates']の各頂点にz座標=-r追加する。
    coordinates_np = pd.DataFrame(face_data['coordinates'], columns=['index','x','y'])
    
    coordinates_np['z'] = -r

    # リスト化してから、データに差し戻す
    coordinates_np_list = coordinates_np.values.tolist()
    development_data[0] = {
        'coordinates': coordinates_np_list,
        'center': south_pole
    }
    print(f'{development_data=}')
    # ↓これを使って回転行列と平行移動ベクトルを求める。
    rotation_matrix_to_south_pole, translate_vector_to_south_pole = compute_transformation_matrices(vertices, polygons, development_data) # type: ignore

    # 行列方程式を解いて回転行列を計算
    # rotation_matrix_to_south_pole = solve_rotation_matrix_equation(center_0, south_pole)

    # vertices を回転
    rotated_vertices = [np.dot(v, rotation_matrix_to_south_pole[0]) + translate_vector_to_south_pole[0] for v in vertices] # type: ignore

    return rotated_vertices, polygons  # rotated_vertices, polygons を返す


def calculate_planar_normal_vectors(vertices, polygons):
    """
    面の法線ベクトルを計算します。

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


def calculate_plane_equations_d(vertices, polygons, planar_normal_vectors):
    """
    平面方程式のdを計算します。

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

