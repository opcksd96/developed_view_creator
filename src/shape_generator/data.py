'''

'''
import numpy as np

from utils import data, geometry, info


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
