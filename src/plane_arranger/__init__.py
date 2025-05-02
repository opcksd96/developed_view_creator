'''
このファイルは、主に、展開図作成時の、平面操作に関する関数群が入っています。
具体的には、以下のものが入っています。

rotate_to_south_pole() : 面の中心を南極点に回転させる関数。
calculate_coordinates() : 頂点列の座標を決定する関数。
arrange_faces_random_walk() : ランダムウォークで面を配置する関数（分割された関数を含む）。
find_connected_face() : 接続する面を探索する関数。
calculate_center() : 対象面の中心座標を計算する関数。
reorder_circular() : 配列を並び替える関数。
reorder_hexagon_coordinates() : 六角形の座標を並び替える関数。
select_next_base_and_direction() : 次の基準面と探索方向を選択する関数。

'''
import copy
import numpy as np
import pandas as pd

from utils import data, geometry
from .coordinate_calculation import calculate_coordinates
from .transformation_calculation import compute_rotation_matrix, \
                                        compute_translation_vector, \
                                        compute_transformation_matrices
from .face_arrangement import   calculate_y_limits, \
                                find_connected_face, \
                                calculate_center, \
                                reorder_circular, \
                                reorder_hexagon_coordinates, \
                                process_connected_face, \
                                all_directions_explored, \
                                select_next_base_and_direction, \
                                arrange_faces_random_walk

def create_developed_view_data(globe_shape_data):
    # 面0を、平面の基準面にする操作。
    # 頂点0をx軸と270°をなす角に回転して、原点を中心座標にするように移動する
    # 、、、はずだったけど、頂点0の座標を[0, -r]に設定すれば問題なかった。

    # development_dataを初期化する。
    # 空の辞書にする。
    rotated_face_data = {}

    # 中身を作る。
    vertex_data = {
        'coordinates': [],
        'center': np.array([0.0, 0.0])
    }

    # 各面の仮の2d座標を設定する。([vertex_index, 0.0, 0.0])
    for face_index, vertices_indices in globe_shape_data['faces'].items():
        # print(f'{face_index=}')
        # print(f'{vertices_indices=}')
        rotated_face_data[face_index] = copy.deepcopy(vertex_data)
        # print(f'{rotated_face_data=}')
        coordinates = []
        for vertex_index in vertices_indices:
            coordinates.append([int(vertex_index), 0.0, 0.0])
        rotated_face_data[face_index]['coordinates'] = copy.deepcopy(coordinates)

    # 辞書を初期化する。
    development_data = {}

    #面0のデータをとりあえず埋めておく。
    development_data[0] = copy.deepcopy(rotated_face_data[0])

    # 面0の頂点0を[int(0), 0.0, -globe_shape_data['constants']['outer_radius_pentagon']]に設定する。
    # print(development_data[0]['coordinates'][0])
    development_data[0]['coordinates'][0][2] = -globe_shape_data['constants']['outer_radius_pentagon']

    # それ以外のデータを計算する。
    development_data[0] = calculate_coordinates(development_data[0], rotation_angle=2 * np.pi / 5)

    # load_data_from_pickle 関数を使用してデータを読み込む
    # save_data_to_pickle(development_data, "development_data.pickle", use_google_drive=False)
    # globe_shape_data = load_data_from_pickle('globe_shape_data.pickle', use_google_drive=False)
    # load_data_from_pickle 関数を使用してデータを読み込む
    # save_data_to_pickle(rotated_face_data, "rotated_face_data_0.pickle", use_google_drive=False)
    # globe_shape_data = load_data_from_pickle('globe_shape_data.pickle', use_google_drive=False)
    # 面0を基準として開始して、展開図の図面を完成させる。
    development_data = arrange_faces_random_walk(development_data,
                                                rotated_face_data,
                                                globe_shape_data['constants']['inner_radius_pentagon'],
                                                globe_shape_data['constants']['inner_radius_hexagon'])

    # 結果を確認
    # plot_all_faces(development_data, title="All Faces in Development Data", distance_side5=distance_side5, distance_side6=distance_side6)

    # 戻ってきたデータを統合する
    # globe_shape_data
    for face_index in range(len(globe_shape_data['projection_data'])):

        # 面の中心座標を取得する。
        Center2d_x, Center2d_y = development_data[face_index]['center']
        Center2d_z = 0.0

        for vertex_key in range(len(development_data[face_index]['coordinates'])):
            # 平面化された頂点座標を取得する。
            vertex2d_index, x, y = development_data[face_index]['coordinates'][vertex_key]
            z = 0.0

            # 面の中心座標を原点とする局所座標系を作成する。
            local_coordinates_x = x - Center2d_x
            local_coordinates_y = y - Center2d_y
            local_coordinates_z = z - Center2d_z

            # 頂点座標を球面座標に変換する。
            if np.isclose(local_coordinates_z, 0.0):
                r, theta = geometry.cartesian_to_polar(local_coordinates_x, local_coordinates_y)
            else:
                raise ValueError('z座標が 0.0 ではありませんでした。処理を中止します。')
            # theta を 0 <= theta < 360 の範囲に収める。
            theta = np.mod(np.rad2deg(theta), 360)
            globe_shape_data['projection_data'][face_index]['vertices2d'][vertex2d_index] = {
                'x': data.set_near_zero_to_zero(x),
                'y': data.set_near_zero_to_zero(y),
                'z': data.set_near_zero_to_zero(z),
                'r': data.set_near_zero_to_zero(r),
                'theta': data.set_near_zero_to_zero(theta)
            }

    # print(globe_shape_data['projection_data'])

    # 立体上に投影される仮想外接球上の座標を、展開図上の座標へ一次変換する
    # 回転行列 rotation_matrices と, 平行移動ベクトル translation_vectors
    # を計算する。
    vertices = []
    for vertex_index in range(60):
        vertex = pd.DataFrame(globe_shape_data['vertices'])[vertex_index].tolist()
        vertices.append([vertex[0], vertex[1], vertex[2]])
    faces = []
    for face in globe_shape_data['faces'].values():
        faces.append(face)
    rotation_matrices, translation_vectors = compute_transformation_matrices(vertices, faces, development_data)

    # 回転行列と平行移動ベクトルをデータに格納する
    for face_index in range(len(globe_shape_data['faces'])):
        # 回転行列
        globe_shape_data['projection_data'][face_index]['transformation_matrix'] = rotation_matrices[face_index]
        # 平行移動ベクトル
        globe_shape_data['projection_data'][face_index]['translation_vector'] = translation_vectors[face_index]

    # 完成した2dデータをもとに各面の最近接平面のインデックスのリストを保管する。
    globe_shape_data['adjacency_data'] = geometry.create_adjacency_data_by_intersection_ordered_revised(globe_shape_data)
    # print(globe_shape_data['adjacency_data'])

    # load_data_from_pickle 関数を使用してデータを読み込む
    # save_data_to_pickle(globe_shape_data, "globe_shape_data.pickle", use_google_drive=False)
    # globe_shape_data = load_data_from_pickle('globe_shape_data.pickle', use_google_drive=False)
    return globe_shape_data
