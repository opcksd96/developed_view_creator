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
import copy
import numpy as np

from .coordinate_calculation import calculate_face_centers, calculate_planar_normal_vectors, calculate_plane_equations_d
from .core import generate_truncated_icosahedron_core
from utils import data, geometry, info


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


def initialize_globe_shape_data(globe_shape_data):
    """globe_shape_data を初期化する関数"""
    globe_shape_data = {
        'vertices': {},
        'faces': {},
        'projection_data': {},
        'adjacency_data': {},
        'constants': {}
    }
        # globe_shape_data を初期化
    return globe_shape_data


def register_vertices_data(globe_shape_data, vertices):
    """頂点座標データを登録する関数"""
    for i, vertex in enumerate(vertices):
        x, y, z = vertex
        r, theta, phi, u, v = geometry.cartesian_to_spherical(x, y, z)
        globe_shape_data['vertices'][i] = {
            'x': data.set_near_zero_to_zero(x),
            'y': data.set_near_zero_to_zero(y),
            'z': data.set_near_zero_to_zero(z),
            'r': data.set_near_zero_to_zero(r),
            'theta': data.set_near_zero_to_zero(theta),
            'phi': data.set_near_zero_to_zero(phi),
            'u': data.set_near_zero_to_zero(u),
            'v': data.set_near_zero_to_zero(v)
        }
    return globe_shape_data


def register_faces_data(globe_shape_data, faces):
    """faces データを登録する関数"""
    for face_index in range(len(faces)):
        globe_shape_data['faces'][face_index] = faces[face_index]
    return globe_shape_data


def initialize_projection_data(globe_shape_data):
    """projection_data を初期化する関数"""
    for i in range(32):
        globe_shape_data['projection_data'][i] = {
            'face_type': '',
            'vertices3d': {},
            'vertices2d': {},
            'center3d': {},
            'center2d': {},
            "plane_equation": [],
            "transformation_matrix": [],
            "translation_vector": [],
        }
    return globe_shape_data


def register_face_types(globe_shape_data):
    """各面の形状を登録する関数"""
    for face_index in range(len(globe_shape_data['faces'])):
        globe_shape_data['projection_data'][face_index]['face_type'] = \
            'pentagon' if len(globe_shape_data['faces'][face_index]) == 5 else 'hexagon'
    return globe_shape_data


def register_face_vertices(globe_shape_data):
    """面の頂点座標を登録する関数"""
    for face_index, vertices_indices in globe_shape_data['faces'].items():
        for vertex_index in vertices_indices:
            globe_shape_data['projection_data'][face_index]['vertices3d'][vertex_index] = \
                globe_shape_data['vertices'][vertex_index]
    return globe_shape_data


def calculate_center3d(globe_shape_data):
    """center3d を計算する関数"""
    for face_index in range(len(globe_shape_data['projection_data'])):
        vertices3d = info.get_face_vertices_3d(globe_shape_data, face_index)
        vertices3d_list = list()
        for vertex3d in vertices3d:
            vertices3d_list.append(vertex3d['coordinates'])
        x, y, z = np.mean(vertices3d_list, axis=0)
        r, theta, phi, u, v = geometry.cartesian_to_spherical(x, y, z)
        globe_shape_data['projection_data'][face_index]['center3d'] = {
            'x': data.set_near_zero_to_zero(x),
            'y': data.set_near_zero_to_zero(y),
            'z': data.set_near_zero_to_zero(z),
            'r': data.set_near_zero_to_zero(r),
            'theta': data.set_near_zero_to_zero(theta),
            'phi': data.set_near_zero_to_zero(phi),
            'u': data.set_near_zero_to_zero(u),
            'v': data.set_near_zero_to_zero(v)
        }
    return globe_shape_data


def calculate_plane_equation(globe_shape_data):
    """各面の平面方程式を計算する関数"""
    for face_index in range(len(globe_shape_data['projection_data'])):
        vertices3d = info.get_face_vertices_3d(globe_shape_data, face_index)
        coordinates = list()
        for vertex3d in vertices3d:
            coordinates.append(vertex3d['coordinates'])
        center3d = info.get_face_center3d(globe_shape_data, face_index)
        v1 = np.array(coordinates[1]) - np.array(coordinates[0])
        v2 = np.array(coordinates[2]) - np.array(coordinates[0])
        normal_vector = np.cross(v1, v2)
        normal_vector = normal_vector / np.linalg.norm(normal_vector)
        a, b, c = normal_vector
        d = -np.dot(normal_vector, center3d)
        globe_shape_data['projection_data'][face_index]['plane_equation'] = {
            'a': data.set_near_zero_to_zero(a),
            'b': data.set_near_zero_to_zero(b),
            'c': data.set_near_zero_to_zero(c),
            'd': data.set_near_zero_to_zero(d)
        }
    return globe_shape_data


def calculate_face_constants(globe_shape_data):
    """
    地球の半径（切頂二十面体の中心から頂点までの距離）と、
    正五角形と正六角形の面の中心から頂点までの距離と辺までの距離を計算し、
    globe_shape_data['constants'] に格納する関数

    Args:
        globe_shape_data (dict): globe_shape_data 辞書
    """
    # face_data['faces'][0] (pentagon) の vertices3d を使用
    pentagon_vertices = globe_shape_data['projection_data'][0]['vertices3d']
    pentagon_center = globe_shape_data['projection_data'][0]['center3d']

    # face_data['faces'][12] (hexagon) の vertices3d を使用
    hexagon_vertices = globe_shape_data['projection_data'][12]['vertices3d']
    hexagon_center = globe_shape_data['projection_data'][12]['center3d']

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
    pentagon_vertices = globe_shape_data['projection_data'][0]['vertices3d']
    pentagon_center = globe_shape_data['projection_data'][0]['center3d']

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
    hexagon_vertices = globe_shape_data['projection_data'][12]['vertices3d']
    hexagon_center = globe_shape_data['projection_data'][12]['center3d']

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

    globe_shape_data['constants'] = {
        "earth_radius": data.set_near_zero_to_zero(earth_radius),  # 地球(儀)の半径
        "inner_radius_pentagon": data.set_near_zero_to_zero(distance_side5),  # 正五角形の面の中心から辺までの距離（旧: distance_side5)
        "inner_radius_hexagon":  data.set_near_zero_to_zero(distance_side6),  # 正六角形の面の中心から辺までの距離（旧: distance_side6)
        "outer_radius_pentagon": data.set_near_zero_to_zero(face_radius_pentagon),  # 正五角形の面の中心から頂点までの距離(旧: face_)
        "outer_radius_hexagon":  data.set_near_zero_to_zero(face_radius_hexagon)  # 正六角形の面の中心から頂点までの距離(旧: face_)
    }
    
    return globe_shape_data


def create_globe_shape_data(vertices, faces):
    """
    切頂二十面体の形状データを作成する関数
    """
    globe_shape_data = {}
    globe_shape_data = initialize_globe_shape_data(globe_shape_data)
    globe_shape_data = register_vertices_data(globe_shape_data, vertices)
    globe_shape_data = register_faces_data(globe_shape_data, faces)
    globe_shape_data = initialize_projection_data(globe_shape_data)
    globe_shape_data = register_face_types(globe_shape_data)
    globe_shape_data = register_face_vertices(globe_shape_data)
    globe_shape_data = calculate_center3d(globe_shape_data)
    globe_shape_data = calculate_plane_equation(globe_shape_data)
    globe_shape_data = calculate_face_constants(globe_shape_data)
    # print(f'{globe_shape_data=}')
    return globe_shape_data
