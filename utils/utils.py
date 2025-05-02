'''
このファイルには、ほかのファイルの処理に必要な補助関数が入っています。
具体的には、以下の通りです。

cartesian_to_spherical() : 直交座標を球面座標に変換する関数。
cartesian_to_polar() : 直交座標を極座標に変換する関数。
spherical2lonlat() : 球面座標を経度緯度に変換する関数。
set_near_zero_to_zero() : ほぼゼロの値をゼロにする関数。
compute_rotation_matrix() : 回転行列を計算する関数。
compute_translation_vector() : 平行移動ベクトルを計算する関数。
compute_transformation_matrices() : 変換行列を計算する関数。
create_adjacency_data_by_intersection_ordered_revised() : 隣接データを作成する関数。
convert_ndarray_to_list() : NumPy配列をリストに変換する関数。
print_center_coordinates() : 中心座標をフォーマットして表示する関数
print_vertex_indices() : 頂点インデックスをリスト形式で表示する関数
print_coordinates_as_dataframe() : 座標を DataFrame 形式で表示する関数
print_development_data() : development_data[target_face] を表示する関数
'''
import numpy as np
import pandas as pd
import data

def set_face_indices(globe_shape_data, face_index, indices):
    """
    globe_shape_data の指定された面の indices を設定する関数。

    Args:
        globe_shape_data (dict): 地球儀形状データ。
        face_index (int): 面のインデックス。
        indices (list): 設定する面の頂点インデックスのリスト。

    Raises:
        TypeError: indices が list 型でない場合。
    """
    if not isinstance(indices, list):
        raise TypeError("indices は list 型である必要があります。")
    globe_shape_data['projection_data'][face_index]['indices'] = indices


def set_face_transformation_matrix(globe_shape_data, face_index, transformation_matrix):
    """
    globe_shape_data の指定された面の transformation_matrix を設定する関数。

    Args:
        globe_shape_data (dict): 地球儀形状データ。
        face_index (int): 面のインデックス。
        transformation_matrix (numpy.ndarray): 設定する面の変換行列。

    Raises:
        TypeError: transformation_matrix が numpy.ndarray 型でない場合。
    """
    if not isinstance(transformation_matrix, np.ndarray):
        raise TypeError("transformation_matrix は numpy.ndarray 型である必要があります。")
    globe_shape_data['projection_data'][face_index]['transformation_matrix'] = transformation_matrix


def set_face_translation_vector(globe_shape_data, face_index, translation_vector):
    """
    globe_shape_data の指定された面の translation_vector を設定する関数。

    Args:
        globe_shape_data (dict): 地球儀形状データ。
        face_index (int): 面のインデックス。
        translation_vector (numpy.ndarray): 設定する面の平行移動ベクトル。

    Raises:
        TypeError: translation_vector が numpy.ndarray 型でない場合。
    """
    if not isinstance(translation_vector, np.ndarray):
        raise TypeError("translation_vector は numpy.ndarray 型である必要があります。")
    globe_shape_data['projection_data'][face_index]['translation_vector'] = translation_vector


def calculate_face_constant(face_data):
    """
    地球の半径（切頂二十面体の中心から頂点までの距離）と、
    正五角形と正六角形の面の中心から頂点までの距離と辺までの距離を計算し、
    face_data['constants'] に格納する関数

    Args:
        face_data (dict): face_data 辞書
    """
    # face_data['faces'][0] (pentagon) の vertices3d を使用
    pentagon_vertices = face_data['projection_data'][0]['vertices3d']
    pentagon_center = face_data['projection_data'][0]['center3d']

    # face_data['faces'][12] (hexagon) の vertices3d を使用
    hexagon_vertices = face_data['projection_data'][12]['vertices3d']
    hexagon_center = face_data['projection_data'][12]['center3d']

    # 地球の半径（切頂二十面体の中心から頂点までの距離を計算）
    earth_radius = np.linalg.norm(
        np.array([
            pentagon_vertices[list(pentagon_vertices.keys())[0]]['x'] ,
            pentagon_vertices[list(pentagon_vertices.keys())[0]]['y'] ,
            pentagon_vertices[list(pentagon_vertices.keys())[0]]['z']
        ])
    )

    # 正五角形の面の中心から頂点までの距離を計算
    face_radius_pentagon = np.linalg.norm(
        np.array([
            pentagon_vertices[list(pentagon_vertices.keys())[0]]['x'], pentagon_vertices[list(pentagon_vertices.keys())[0]]['y'], pentagon_vertices[list(pentagon_vertices.keys())[0]]['z']])
            - np.array([pentagon_center['x'], pentagon_center['y'], pentagon_center['z']]))

    # 正六角形の面の中心から頂点までの距離を計算
    face_radius_hexagon = np.linalg.norm(
        np.array([
            hexagon_vertices[list(hexagon_vertices.keys())[0]]['x'],hexagon_vertices[list(hexagon_vertices.keys())[0]]['y'],hexagon_vertices[list(hexagon_vertices.keys())[0]]['z']])
            - np.array([hexagon_center['x'], hexagon_center['y'], hexagon_center['z']
        ])
    )

    # 正五角形の面の中心から辺までの距離を計算
    pentagon_vertices = face_data['projection_data'][0]['vertices3d']
    pentagon_center = face_data['projection_data'][0]['center3d']

    # 頂点の座標を numpy 配列に変換
    vertex_coords = np.array([[
        pentagon_vertices[v_index]['x'] , 
        pentagon_vertices[v_index]['y'] ,
        pentagon_vertices[v_index]['z'] ,
    ] for v_index in pentagon_vertices])
    center_coord = np.array([
        pentagon_center['x'] , 
        pentagon_center['y'] ,
        pentagon_center['z'] ,
    ])

    # 中心から辺までの距離を計算 (辺のベクトルを利用)
    side_vector = vertex_coords[1] - vertex_coords[0]  # 辺のベクトル
    distance_side5 = np.linalg.norm(vertex_coords[0] - center_coord + 0.5 * side_vector)  # 修正

    # 正六角形の面の中心から辺までの距離を計算
    hexagon_vertices = face_data['projection_data'][12]['vertices3d']
    hexagon_center = face_data['projection_data'][12]['center3d']

    # 頂点の座標を numpy 配列に変換
    vertex_coords = np.array([[
        hexagon_vertices[v_index]['x'], 
        hexagon_vertices[v_index]['y'],
        hexagon_vertices[v_index]['z'],
        ] for v_index in hexagon_vertices])
    center_coord = np.array([hexagon_center['x'], hexagon_center['y'], hexagon_center['z']])

    # 中心から辺までの距離を計算 (辺のベクトルを利用)
    side_vector = vertex_coords[1] - vertex_coords[0]  # 辺のベクトル
    distance_side6 = np.linalg.norm(vertex_coords[0] - center_coord + 0.5 * side_vector) # 修正

    face_data['constants'] = {
        "earth_radius": data.set_near_zero_to_zero(earth_radius),  # 地球(儀)の半径
        "inner_radius_pentagon": data.set_near_zero_to_zero(distance_side5),  # 正五角形の面の中心から辺までの距離（旧: distance_side5)
        "inner_radius_hexagon":  data.set_near_zero_to_zero(distance_side6),  # 正六角形の面の中心から辺までの距離（旧: distance_side6)
        "outer_radius_pentagon": data.set_near_zero_to_zero(face_radius_pentagon),  # 正五角形の面の中心から頂点までの距離(旧: face_)
        "outer_radius_hexagon":  data.set_near_zero_to_zero(face_radius_hexagon)  # 正六角形の面の中心から頂点までの距離(旧: face_)
    }

