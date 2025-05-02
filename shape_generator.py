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
from icosphere import icosahedron
from scipy.spatial import distance_matrix
from itertools import permutations
import pandas as pd
import numpy_indexed as npi

import plane_arranger
from utils import data
from utils import geometry
from utils import info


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
    
    # ほかの頂点な座標を計算する。
    face_data = plane_arranger.calculate_coordinates(face_data, rotation_angle=2*np.pi/5)
    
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
    rotation_matrix_to_south_pole, translate_vector_to_south_pole = plane_arranger.compute_transformation_matrices(vertices, polygons, development_data) # type: ignore

    # 行列方程式を解いて回転行列を計算
    # rotation_matrix_to_south_pole = solve_rotation_matrix_equation(center_0, south_pole)

    # vertices を回転
    rotated_vertices = [np.dot(v, rotation_matrix_to_south_pole[0]) + translate_vector_to_south_pole[0] for v in vertices] # type: ignore

    return rotated_vertices, polygons  # rotated_vertices, polygons を返す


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
    rotated_vertices, polygons = rotate_to_south_pole(new_vertices, polygons)

    # 頂点座標を正規化する。
    rotated_vertices = [(np.array(v) / np.linalg.norm(np.array(v))).tolist() for v in rotated_vertices]
    
    return rotated_vertices, polygons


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


def create_globe_shape_data(vertices, faces):
    # globe_shape_data を初期化
    globe_shape_data = {
        'vertices': {},                    # 頂点の座標データ * 60
        'faces': {},                       # 多角形の配列データ * 32
        'projection_data': {},             # プロジェクションデータ * 32
        'adjacency_data': {},              # 隣接データ * 32
        'constants': {}                    # 計算用定数 * 5
    }

    # 'faces' を初期化
    for i in range(32):
        globe_shape_data['projection_data'][i] = {
            'face_type': '',                # face_typeを空の文字列で初期化
            'vertices3d': {},               # vertices3d を空の辞書で初期化
            'vertices2d': {},               # vertices2d を空の辞書で初期化
            'center3d': {},                 # center3d を空の辞書で初期化
            'center2d': {},                 # center2d を空の辞書で初期化
            "plane_equation": [],           # plane_equationを空のリストで初期化
            "transformation_matrix": [],    # transformation_matrixを空のリストで初期化
            "translation_vector": [],       # translation_vectorを空のリストで初期化
        }

    # 頂点座標をデータの中に配置する。
    # facesを、facesへ
    for face_index in range(len(faces)):
        globe_shape_data['faces'][face_index] = faces[face_index]
        # print(globe_shape_data['faces'])

    # 各面の形状を登録する
    for face_index in range(len(globe_shape_data['faces'])):
        # face_typeに面の形状情報を登録する。
        globe_shape_data['projection_data'][face_index]['face_type'] = 'pentagon' if len(globe_shape_data['faces'][face_index]) == 5 else 'hexagon'

    # 切頂二十面体の頂点の座標データを格納する
    globe_shape_data['vertices'] = {}
    # 頂点座標を辞書に格納する
    for i, vertex in enumerate(vertices):
        # 正規化された頂点座標を取得する。
        x, y, z = vertex

        # 頂点座標を球面座標に変換する。
        r, theta, phi, u, v = geometry.cartesian_to_spherical(x, y, z)

        # 数値データを辞書に格納する
        globe_shape_data['vertices'][i] = {
            'x': data.set_near_zero_to_zero(x), 
            'y': data.set_near_zero_to_zero(y),
            'z': data.set_near_zero_to_zero(z),
            'r': data.set_near_zero_to_zero(r),
            'theta': data.set_near_zero_to_zero(theta),
            'phi': data.set_near_zero_to_zero(phi),
            'u': data.set_near_zero_to_zero(u),
            'v': data.set_near_zero_to_zero(v)}

    # 面の頂点座標を登録する。
    # 面のインデックス番号でループ
    for face_index, vertices_indices in globe_shape_data['faces'].items():
        # print(vertices_indices)
        # 面の頂点のインデックス番号でループ
        for vertex_index in vertices_indices:
            # 対応する頂点座標を、面の頂点座標に登録する。
            # display(globe_shape_data['vertices'][vertex_index])
            globe_shape_data['projection_data'][face_index]['vertices3d'][vertex_index] = \
                globe_shape_data['vertices'][vertex_index]

        # 面の頂点座標を表示する。
        # display(globe_shape_data['faces'][face_index]['vertices3d'])

    # center3d の計算
    for face_index in range(len(globe_shape_data['projection_data'])):
        # 面の頂点座標を取得する。
        vertices3d = info.get_face_vertices_3d(globe_shape_data, face_index)

        # 頂点座標をリストに格納する。
        vertices3d_list = list()
        for vertex3d in vertices3d:
            vertices3d_list.append(vertex3d['coordinates'])

        # 頂点座標の平均を計算する。
        x, y, z = np.mean(vertices3d_list, axis=0)

        # 頂点座標を球面座標に変換する。
        r, theta, phi, u, v = geometry.cartesian_to_spherical(x, y, z)

        # 結果を表示する。
        # display(x, y, z, r, np.rad2deg(theta), np.rad2deg(phi), u, v)

        # 数値データを辞書に格納する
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

        # 結果を表示する。
        # display(globe_shape_data['faces'][face_index]['center3d'])

    # 各面の平面方程式の係数(a, b, c, d)を計算して格納する。
    face_index = 0  # 取得したい面のインデックス

    for face_index in range(len(globe_shape_data['projection_data'])):
        # 頂点座標と中心座標を取得
        # 面の頂点座標を取得する。
        vertices3d = info.get_face_vertices_3d(globe_shape_data, face_index)

        # 頂点座標をリストに格納する。
        coordinates = list()
        for vertex3d in vertices3d:
            coordinates.append(vertex3d['coordinates'])

        # 面の中心座標を取得する。
        center3d = info.get_face_center3d(globe_shape_data, face_index)

        # 3つの頂点の座標から、2つのベクトルを計算
        v1 = np.array(coordinates[1]) - np.array(coordinates[0])
        v2 = np.array(coordinates[2]) - np.array(coordinates[0])

        # 2つのベクトルの外積を計算。これが法線ベクトル (a, b, c) になる。
        normal_vector = np.cross(v1, v2)

        # 法線ベクトルを正規化(ノルムが1)
        normal_vector = normal_vector / np.linalg.norm(normal_vector)

        # 法線ベクトルを係数に置き換え。
        a, b, c = normal_vector

        # 法線ベクトルと中心座標を使って、定数項 d を計算
        d = -np.dot(normal_vector, center3d)

        # 数値データを辞書に格納する
        globe_shape_data['projection_data'][face_index]['plane_equation'] = {
            'a': data.set_near_zero_to_zero(a), 
            'b': data.set_near_zero_to_zero(b),
            'c': data.set_near_zero_to_zero(c),
            'd': data.set_near_zero_to_zero(d)
            }

        # 係数を表示する。
        # display(['a: ', a, 'b: ', b, 'c:' , c, 'd: ', d])  # 例: [a, b, c, d] = [0.0, 0.0, 1.0, -1.0]  # 例: [a, b, c, d])

    # 各定数情報を保存する。
    data.calculate_face_constant(globe_shape_data)
    # print(globe_shape_data['faces'])

    return globe_shape_data
