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
import csv
import numpy as np
import pandas as pd
import random
import copy

# import shape_generator
import data_loader as data_loader
import print_utils as print_utils
from utils import data
from utils import geometry
# import utils.utils as utils

def calculate_coordinates(face_data, rotation_angle=np.pi/3):  # デフォルトの回転角度を設定
    """
    頂点列の座標を決定する関数
    Args:
        face_data: 面データ (development_data[18] など)
        rotation_angle: 回転角度 (ラジアン) - デフォルトは60度
    Returns:
        座標が更新された面データ
    """
    print("calculate_coordinates 関数を実行します")

    center = face_data['center']
    # print(f"center: {center}")
    coordinates = face_data['coordinates']
    # print(f"coordinates: {coordinates}")

    # 開始点の座標 (A)
    start_point_coord = coordinates[0][1:]
    # print(f"開始点の座標: {start_point_coord}")

    # 中心と開始点を結ぶ線分がx軸となす角Θを求める
    # theta = math.atan2(
    #     start_point_coord[1] - center[1], 
    #     start_point_coord[0] - center[0])
    # print(f"theta: {theta}")  # ラジアンで表示
    # print(f"theta (度): {math.degrees(theta)}")  # 度で表示

    # 時計回りに座標を回転移動する行列 (Tr) - 転置行列を直接定義
    rotation_matrix = np.array([[np.cos(rotation_angle), np.sin(rotation_angle)],
                                [-np.sin(rotation_angle), np.cos(rotation_angle)]])
    # print(f"rotation_matrix: {rotation_matrix}")

    # 開始点以外の頂点の座標を計算
    current_coord = start_point_coord
    for i in range(len(coordinates)):
        # vertex_index = int(coordinates[i][0])
        # print(f"vertex_index: {vertex_index}")
        if i != 0:
            # 現在の座標を回転させて新しい座標を計算
            rotated_coord = np.dot(
                np.array(current_coord) - center, rotation_matrix) + center
            # print(f"rotated_coord: {rotated_coord}")

            coordinates[i][1:] = rotated_coord
            # print(f"coordinates[{i}]: {coordinates[i]}")

            # 現在の座標を更新
            current_coord = rotated_coord

    face_data['coordinates'] = coordinates
    # print(f"更新された coordinates: {coordinates}")
    return face_data


def compute_rotation_matrix(source_points, target_points):
    """
    2つの点群間の回転行列を計算する関数

    Kabschアルゴリズムを使用して、source_pointsをtarget_pointsに合わせる回転行列を計算します。

    Args:
        source_points (np.ndarray): 元の点群 (形状: (N, 3))
        target_points (np.ndarray): ターゲットの点群 (形状: (N, 3))

    Returns:
        np.ndarray: 回転行列 (形状: (3, 3))
    """
    source_centered = source_points - np.mean(source_points, axis=0)
    target_centered = target_points - np.mean(target_points, axis=0)
    H = source_centered.T @ target_centered
    U, _, Vt = np.linalg.svd(H)
    rotation_matrix = Vt.T @ U.T
    if np.linalg.det(rotation_matrix) < 0:
        Vt[-1, :] *= -1
        rotation_matrix = Vt.T @ U.T
    return rotation_matrix


def compute_translation_vector(source_points, target_points, rotation_matrix):
    """
    2つの点群間の平行移動ベクトルを計算する関数

    回転行列で回転させたsource_pointsをtarget_pointsに合わせる平行移動ベクトルを計算します。

    Args:
        source_points (np.ndarray): 元の点群 (形状: (N, 3))
        target_points (np.ndarray): ターゲットの点群 (形状: (N, 3))
        rotation_matrix (np.ndarray): 回転行列 (形状: (3, 3))

    Returns:
        np.ndarray: 平行移動ベクトル (形状: (3,))
    """
    rotated_points = source_points @ rotation_matrix.T
    translation_vector = np.mean(target_points, axis=0) - np.mean(rotated_points, axis=0)
    return translation_vector


def compute_transformation_matrices(vertices, faces, development_data):
    """
    切頂二十面体の各平面を展開図面に展開するための、回転行列と平行移動ベクトルを計算する関数

    Args:
        vertices (list): 切頂二十面体の頂点座標のリスト
        faces (list): 切頂二十面体の面の頂点インデックスのリスト
        development_data (dict): 展開図面のデータ

    Returns:
        tuple: 回転行列のリストと平行移動ベクトルのリスト
    """
    rotation_matrices = {}
    translation_vectors = {}

    for face_index, face in enumerate(faces):
        # 元の面の座標
        original_face = np.array([vertices[i] for i in face])

        # 対応する展開後の座標
        try:
            target_face = np.array([
                [coord[0], coord[1], coord[2], coord[3]]  # 頂点インデックス, x座標, y座標, z座標(常に0)
                # for coord in sorted(development_data[str(face_index)]["coordinates"], key=lambda x: face.index(x[0]))
                for coord in sorted(development_data[face_index]["coordinates"], key=lambda x: face.index(x[0]))
            ])
        except IndexError:
            target_face = np.array([
                [coord[0], coord[1], coord[2], 0.0]  # 頂点インデックス, x座標, y座標, z座標(常に0)
                # for coord in sorted(development_data[str(face_index)]["coordinates"], key=lambda x: face.index(x[0]))
                for coord in sorted(development_data[face_index]["coordinates"], key=lambda x: face.index(x[0]))
            ])

        # 回転行列 A を計算
        rotation_matrix = compute_rotation_matrix(original_face, target_face[:, 1:])

        # 平行移動ベクトル X を計算
        translation_vector = compute_translation_vector(original_face, target_face[:, 1:], rotation_matrix)

        # 辞書に格納
        rotation_matrices[face_index] = rotation_matrix
        translation_vectors[face_index] = translation_vector

    return rotation_matrices, translation_vectors


# y_min と y_max を計算する関数
def calculate_y_limits(distance_side5, distance_side6):
    """
    y_min と y_max を計算する関数。

    Args:
        distance_side5 (float): 正五角形の辺の長さ。
        distance_side6 (float): 正六角形の辺の長さ。

    Returns:
        tuple: (y_min, y_max)
    """
    y_min = distance_side5 + distance_side6 * 0.8
    y_max = distance_side5 * 2 + distance_side6 * 5.4
    return y_min, y_max


def find_connected_face(face_data, target_face_index, vertex_index1, vertex_index2):
    """
    指定された2つの頂点を共有する面を探索する関数

    Args:
        face_data: 面データ (rotated_face_data)
        target_face_index: 基準となる面のインデックス (面18)
        vertex_index1: 共有する頂点のインデックス1 (3番目の頂点)
        vertex_index2: 共有する頂点のインデックス2 (4番目の頂点)

    Returns:
        共有する面が見つかった場合、その面のインデックス。
        見つからなかった場合、-1。
    """
    # 基準となる面の頂点インデックスを集合に変換
    target_face_vertices_set = set(int(coord[0]) for coord in face_data[target_face_index]['coordinates'])
    # print(f"target_face_vertices_set: {target_face_vertices_set}")  # デバッグメッセージを追加
    
    # rotated_face_data をループで処理
    for i in range(len(face_data)):  # 逆順でループ
        if i != target_face_index:  # 基準となる面自身は除外
            # 各面の頂点インデックスを集合に変換
            face_vertices_set = set(int(coord[0]) for coord in face_data[i]['coordinates'])
            # print(f"face_vertices_set: {face_vertices_set}")  # デバッグメッセージを追加

            # 2つの頂点を共有しているか判定 (積集合が2つの頂点を含む)
            if {vertex_index1, vertex_index2}.issubset(target_face_vertices_set & face_vertices_set):
                print(f"面 {i} は {int(vertex_index1)=} と {int(vertex_index2)=} を共有しています")  # デバッグメッセージを追加
                return (i, target_face_vertices_set & face_vertices_set)

    # 共有する面が見つからなかった場合、-1を返す
    print("共有する面が見つかりませんでした")  # デバッグメッセージを追加
    return (-1, None)


def calculate_center(development_data, base_face, shared_vertices, distance_side):
    """
    ２つの面が共有する辺の中点から、対象面の中心座標を計算する関数

    Args:
        development_data: 展開図のデータ (辞書型)
        base_face: 基準となる面のインデックス (面24)
        shared_vertices: 共有する辺の両端の頂点のインデックス (NumPyセット)
        distance_side: 多角形の辺の長さ（正五角形 or 正六角形）

    Returns:
        center: 面10の中心座標 (NumPy配列)
    """

    # 基準面の中心座標
    base_center = development_data[base_face]['center']

    # 基準面の頂点データを NumPy 配列に変換
    coordinates = np.array(development_data[base_face]['coordinates'])

    # 基準面の頂点インデックスから、共有辺の両端（side1とside2）のインデックスを取得
    # print(f'{development_data[base_face]['coordinates']=}')
    shared_vertices = list(shared_vertices)  # set をリストに変換
	
    side1_index = np.where(coordinates[:, 0] == shared_vertices[0])[0][0]
    side2_index = np.where(coordinates[:, 0] == shared_vertices[1])[0][0]

    # 基準面の頂点インデックスから、共有辺の両端（side1とside2）の座標を取得
    side1_coord = np.array(development_data[base_face]['coordinates'][side1_index][1:])
    side2_coord = np.array(development_data[base_face]['coordinates'][side2_index][1:])

    # 共有する辺の中点を計算
    shared_edge_midpoint = (side1_coord + side2_coord) / 2

    # 共有する辺の中点から面10の中心への方向ベクトルを計算
    direction_vector = shared_edge_midpoint - base_center

    # 方向ベクトルを正規化
    direction_vector = direction_vector / np.linalg.norm(direction_vector)

    # 共有する辺の中点から、方向ベクトルの方向に distance_side5 だけ移動した点が面10の中心座標
    center = shared_edge_midpoint + direction_vector * distance_side
    
    return center


def reorder_circular(arr, start_vertex, end_vertex):
    """
    指定された始点と終点を基準に配列を並び替える関数。

    Args:
        arr: 並び替える配列 (リストまたはNumPy配列)
        start_vertex: 始点となる値
        end_vertex: 終点となる値

    Returns:
        並び替えられた配列 (リスト)
    """
    # 配列をNumPy配列に変換
    arr = np.array(arr)
    # print(f"Before rotation: {arr.tolist()}")  # デバッグ用の出力
    # 始点のインデックスを取得
    start_index = np.where(arr == start_vertex)[0][0]

    # 配列をローテーションして始点を先頭に移動
    arr = np.roll(arr, -start_index, axis=0)

    # 終点のインデックスを取得（ローテーション後）
    end_index = np.where(arr == end_vertex)[0][0]

    # デバッグ用の出力
    # print(f"After rotation: {arr.tolist()}")
    # print(f"end_index: {end_index}, len(arr) - 1: {len(arr) - 1}")

    # 終点を最後に移動する処理
    if end_index < len(arr) - 1:  # end_vertex が最後にない場合のみ実行
        arr = np.concatenate([arr[:1], arr[1:][::-1]], axis=0)  # 先頭を固定し、それ以外を逆順にする

    return arr.tolist()


def reorder_hexagon_coordinates(face_data):
    """
    正六角形の coordinates を並び替え、中心と頂点を結んだ線分と x 軸のなす角が
    330°（または近い角度）の頂点を配列の最初に移動する。

    Args:
        face_data (dict): 面データ（'center' と 'coordinates' を含む辞書）

    Returns:
        list: 並び替えられた coordinates
    """
    center = np.array(face_data['center'])
    coordinates = np.array(face_data['coordinates'])

    # 中心と各頂点を結んだ線分が x 軸となす角度を計算
    angles = []
    for coord in coordinates:
        vertex = np.array(coord[1:])  # x, y 座標
        angle_rad = np.atan2(vertex[1] - center[1], vertex[0] - center[0])  # ラジアン
        angle_deg = np.degrees(angle_rad)  # 度に変換
        angle_deg = angle_deg if angle_deg >= 0 else angle_deg + 360  # 0～360°に変換
        angles.append(angle_deg)

    # 角度が 330° に最も近い頂点を探す
    target_index = np.argmin([abs(angle - 300) for angle in angles])

    # 配列をローテーションして、ターゲットの頂点を最初に移動
    reordered_coordinates = np.roll(coordinates, -target_index, axis=0)

    return reordered_coordinates.tolist()


def process_connected_face(development_data, rotated_face_data, base_face, search_direction, distance_side5, distance_side6, all_hexagon_done, visited_faces, y_min=-10, y_max=10):
    """
    指定された基準面から接続する面を探索し、対象面の中心座標や頂点座標を計算・更新する関数。

    Args:
        development_data: 展開図のデータ (辞書型)
        rotated_face_data: 回転させた面のデータ (辞書型)
        base_face: 基準となる面のインデックス
        search_direction: 探索方向 (0: 右斜め下, 1:右斜め上, 2:上向き, 3:左斜め上, 4:左斜め下, 5:下向き)
        distance_side5: 正五角形の辺の長さ
        distance_side6: 正六角形の辺の長さ
        all_hexagon_done: 正六角形の処理が完了しているかどうかのフラグ
        visited_faces: 処理済みの面のインデックスを記録するセット
        y_min: y座標の最小値 (デフォルトは -10)
        y_max: y座標の最大値 (デフォルトは 10)

    Returns:
        tuple: (target_face, development_data, reason)
            - target_face: 処理された対象面のインデックス。処理が行われなかった場合は -1。
            - development_data: 更新された展開図のデータ。
            - reason: スキップされた場合の理由（スキップされなかった場合は None）。
    """
    print("----------process_connected_face 関数を実行します----------")  # デバッグメッセージを追加
    reason = None  # スキップ理由を初期化

    # 基準面の頂点数を取得
    # print(f"基準面 {base_face} の頂点数を取得します")  # デバッグメッセージを追加
    # print('development_data.keys(): ',development_data.keys())  # デバッグメッセージを追加
    # print(f'{development_data[base_face]=}')  # デバッグメッセージを追加
    
    if base_face not in development_data.keys() or not development_data[base_face]:  # 未探索の面をスキップ
        reason = f"基準面 {base_face} は development_data に存在しません。スキップします。"
        print('スキップ理由: ',reason)
        print('----------process_connected_face 関数を終了します----------') # デバッグメッセージを追加
        return -1, development_data, reason

    num_vertices = len(development_data[base_face]['coordinates'])
    print(f"基準面 {base_face} の頂点数: {num_vertices}")

    # search_direction が頂点数を超えないようにする
    if search_direction >= num_vertices:
        reason = f"探索方向 {search_direction} は基準面の頂点数 {num_vertices} を超えています。スキップします。"
        print('スキップ理由: ',reason)
        print('----------process_connected_face 関数を終了します----------') # デバッグメッセージを追加
        return -1, development_data, reason

    # 基準面の共有辺の頂点インデックスを取得
    vertex_index1 = development_data[base_face]['coordinates'][search_direction][0]
    vertex_index2 = development_data[base_face]['coordinates'][(search_direction + 1) % num_vertices][0]
    print(f"共有辺の頂点インデックス: {int(vertex_index1)}, {int(vertex_index2)}")

    # 面に接続する面を探索
    connected_face_index = find_connected_face(rotated_face_data, base_face, vertex_index1, vertex_index2)
    if connected_face_index[0] == -1:
        print(f"接続する面が見つかりませんでした: 基準面 {base_face}, 探索方向 {search_direction}")
    else:
        print(f"接続する面が見つかりました: 面 {connected_face_index[0]}")

    # 接続する面が見つからない場合
    if connected_face_index[0] == -1:
        reason = f"接続する面が見つかりませんでした: 基準面 {base_face}, 探索方向 {search_direction}"
        print('スキップ理由: ',reason)
        print('----------process_connected_face 関数を終了します----------') # デバッグメッセージを追加
        return -1, development_data, reason

    target_face = connected_face_index[0]

    # 訪問済みの面をスキップ
    if target_face in development_data.keys():
        reason = f"面 {target_face} はすでに訪問済みです。スキップします。"
        print('スキップ理由: ',reason)
        print('----------process_connected_face 関数を終了します----------') # デバッグメッセージを追加
        return -1, development_data, reason

    # 対象面が正五角形の場合、六角形がすべて配置されるまで処理をスキップ
    if target_face <= 11 and not all_hexagon_done:
        reason = f"面 {target_face} は正五角形ですが、すべての六角形が配置されていません。スキップします。"
        print('スキップ理由: ',reason)
        print('----------process_connected_face 関数を終了します----------') # デバッグメッセージを追加
        return -1, development_data, reason

    # 対象面のインデックスと共有辺の頂点インデックスを取得
    shared_vertices = connected_face_index[1]
    print(f"共有頂点: {shared_vertices}")

    # 対象面のデータを初期化
    development_data[target_face] = {}

    # 正五角形または正六角形の辺の長さを設定
    distance_side = distance_side5 if target_face <= 11 else distance_side6

    # 対象面の中心座標を計算して更新
    center = calculate_center(development_data, base_face, shared_vertices, distance_side)

    # フォーマットして表示
    print_utils.print_center_coordinates(center, message="計算された中心座標")

    # y座標の範囲チェック
    if not (y_min <= center[1] <= y_max):
        reason = f"面 {target_face} の中心座標 {center} が y座標の範囲 [{y_min}, {y_max}] を超えています。スキップします。"
        print('スキップ理由: ',reason)
        print('----------process_connected_face 関数を終了します----------') # デバッグメッセージを追加
        return -target_face, development_data, reason

    development_data[target_face]['center'] = center

    # 頂点インデックスを整列
    development_data[target_face]['coordinates'] = reorder_circular(rotated_face_data[target_face]['coordinates'], vertex_index1, vertex_index2)
    # 対象面の頂点インデックスをリスト形式で表示
    print_utils.print_vertex_indices(development_data[target_face], message=f"面 {target_face} の頂点インデックス:")

    # 対象面の頂点座標を基準面からコピー
    for i in range(len(development_data[target_face]['coordinates'])):
        if development_data[target_face]['coordinates'][i][0] == vertex_index1:
            development_data[target_face]['coordinates'][i][1:] = development_data[base_face]['coordinates'][search_direction][1:]
    print(f'対象面{target_face}の頂点座標を基準面{base_face}からコピーしました。')
    # 対象面のデータを表示
    print_utils.print_development_data(development_data[target_face], message=f"面{target_face}のデータ:")

    # 各頂点の座標を計算
    rotation_angle = 2 * np.pi / 5 if target_face <= 11 else np.pi / 3
    development_data[target_face] = calculate_coordinates(development_data[target_face], rotation_angle)
    print('各頂点の座標を計算しました。')
    # print_coordinates_as_dataframe(development_data[target_face]['coordinates'], message="更新された座標:")

    # 対象面の座標を整列(正六角形の場合)
    print(f"対象面の座標数: {len(development_data[target_face]['coordinates'])}")
    if len(development_data[target_face]['coordinates']) == 6:
        print_utils.print_coordinates_as_dataframe(development_data[target_face]['coordinates'],  development_data[target_face]['center'], message="reorder_hexagon_coordinates実行前:")
        development_data[target_face]['coordinates'] = reorder_hexagon_coordinates(development_data[target_face])
        print('対象面の座標を整列しました。')
        print_utils.print_coordinates_as_dataframe(development_data[target_face]['coordinates'], development_data[target_face]['center'], message="reorder_hexagon_coordinates実行後:")

    # 整列された頂点を DataFrame 形式で表示
    print_utils.print_development_data(development_data[target_face], message=f"面{target_face}のデータ:")

    # 対象面を訪問済みに追加
    visited_faces.add(target_face)
    print(f"訪問済みの面: {visited_faces}")
    print('----------process_connected_face 関数を終了します----------') # デバッグメッセージを追加
    return target_face, development_data, None


def all_directions_explored(explored_directions, start_face=12, end_face=31, directions=6):
    """
    指定された範囲の面がすべての方向を探索済みか確認する関数。

    Args:
        explored_directions (dict): 各面の探索済み方向を記録する辞書。
        start_face (int): チェックを開始する面のインデックス。
        end_face (int): チェックを終了する面のインデックス。
        directions (int): 各面の方向数（デフォルトは6方向）。

    Returns:
        bool: すべての方向が探索済みなら True、それ以外は False。
    """
    for face in range(start_face, end_face + 1):
        if len(explored_directions[face]) < directions:
            return False
    return True


# 次の基準面を選択する関数の修正
def select_next_base_and_direction(development_data, explored_directions):
    """
    次の base_face と search_direction を選択する関数。

    Args:
        development_data (dict): 展開図のデータ。
        explored_directions (dict): 各面の探索済み方向を記録する辞書。

    Returns:
        tuple: (base_face, search_direction)
    """
    for base_face in development_data.keys():
        if not development_data[base_face]:  # 未探索の面をスキップ
            continue
        num_vertices = len(development_data[base_face]['coordinates'])  # 各面の頂点数を取得
        unexplored_directions = set(range(num_vertices)) - explored_directions[base_face]
        if unexplored_directions:
            search_direction = sorted(unexplored_directions)[0]  # 最初の未探索方向を選択
            explored_directions[base_face].add(search_direction)
            return base_face, search_direction

    # 未探索の面がある場合、ランダムに選択
    unexplored_faces = [face for face in development_data.keys() if len(explored_directions[face]) < len(development_data[face]['coordinates'])]
    if unexplored_faces:
        base_face = random.choice(unexplored_faces)
        num_vertices = len(development_data[base_face]['coordinates'])
        unexplored_directions = set(range(num_vertices)) - explored_directions[base_face]
        search_direction = sorted(unexplored_directions)[0]
        explored_directions[base_face].add(search_direction)
        return base_face, search_direction

    # すべて探索済みの場合
    return None, None


# arrange_faces_random_walk 関数内の修正
def arrange_faces_random_walk(development_data, rotated_face_data, distance_side5, distance_side6, max_iterations=1000):
    """
    最初の一列を配置した後、ランダムウォークで六角形だけを配置する関数。

    Args:
        development_data: 展開図のデータ (辞書型)
        rotated_face_data: 回転させた面のデータ (辞書型)
        distance_side5: 正五角形の辺の長さ
        distance_side6: 正六角形の辺の長さ
        max_iterations: ランダムウォークの最大試行回数 (デフォルトは3)
    """
    # y_min と y_max を計算
    y_min, y_max = calculate_y_limits(distance_side5, distance_side6)

    # explored_directions を初期化
    explored_directions = {face: set() for face in range(len(rotated_face_data))}

    visited_faces = set()
    visited_faces.add(0)  # 面0を初期値としてセット
    base_face = 0  # 最初の基準面
    all_hexagon_done = True  # 正六角形がすべて配置済みかを確認

    # スキップされた回数をカウントするカウンターと詳細を記録するリスト
    skip_count = 0
    skip_details = []  # スキップの詳細を記録するリスト
    search_direction = 2  # 上方向を初期値として設定
    hexagon_index = 0  # 1列目の2個目の正六角形のインデックス
    out_of_bounds_faces = []  # 中心のy座標が制限を超えた面のインデックス
    # 最初の一列を上方向に配置
    for _ in range(3):  # 上に3枚配置
        target_face, development_data, reason = process_connected_face(
            development_data,
            rotated_face_data,
            base_face,
            search_direction=search_direction,  # 上方向
            distance_side5=distance_side5,
            distance_side6=distance_side6,
            all_hexagon_done=all_hexagon_done,
            visited_faces=visited_faces,
            y_min=y_min,
            y_max=y_max
        )

        if target_face > 11:
            hexagon_index = target_face

        if reason:
            print(f"スキップ理由: {reason}")
            skip_details.append({"reason": reason, "base_face": base_face, "direction": search_direction})
            continue

        if target_face == -1:
            print("探索失敗: 上方向に配置できませんでした。")
            return development_data

        visited_faces.add(target_face)
        print(f'{visited_faces=}')
        # 探索済み方向を記録
        explored_directions[base_face].add(search_direction)
        # explored_directions[target_face].add((search_direction + 3) % 6)  # 反対方向も記録

        # 次の基準面を更新
        base_face = target_face

    # ランダムウォークで六角形を配置
    base_face = hexagon_index  # 最後に配置した六角形を基準面として設定
    # directions = [0, 1, 2, 3, 4, 5]  # 六角形の探索方向
    hexagon_count = 20  # len(rotated_face_data) - 12  # 正五角形を除外した六角形の数

    # 六角形のみをカウント
    hexagon_visited_count = sum(1 for face in visited_faces if face > 11)

    # forループで試行回数を制限
    for iteration_count in range(max_iterations):
        # すべての方向が探索済みならループを終了
        if all_directions_explored(explored_directions):
            print("すべての方向が探索済みです。ループを終了します。")
            break

        # 次の base_face と search_direction を選択
        if iteration_count != 0:
            base_face, search_direction = select_next_base_and_direction(development_data, explored_directions)
            print(f"基準面 {base_face}, 探索方向 {search_direction}")
        else:
            print(f'{iteration_count=} の時の{base_face=}、{search_direction=}')

        if base_face is None or search_direction is None:
            print("すべての方向が探索済みです。")
            break

        # 配置が完了した場合、ループを終了
        if hexagon_visited_count >= hexagon_count:
            print("すべての六角形が配置されました。")
            break

        # 面を探索して配置
        if base_face < 12:
            reason = f"基準面 {base_face} は正五角形です。探索をスキップします。"
            print(f"スキップ理由: {reason}")
            # skip_details.append({"reason": reason, "base_face": base_face, "direction": search_direction})
            # base_face = random.choice(list([face for face in visited_faces if face >= 12]))  # ランダムに基準面を変更
            # skip_count += 1  # スキップされた回数をカウント
            continue

        # 面を探索して配置
        target_face, development_data, reason = process_connected_face(
            development_data,
            rotated_face_data,
            base_face,
            search_direction=search_direction,
            distance_side5=distance_side5,
            distance_side6=distance_side6,
            all_hexagon_done=False,
            visited_faces=visited_faces,
            y_min=y_min,
            y_max=y_max
        )

        # 空のデータを確認して削除
        empty_faces = [index for index, data in development_data.items() if data == {}]
        for empty_face in empty_faces:
            del development_data[empty_face]  # 空のデータを削除
            if empty_face in visited_faces:
                print(f"面 {empty_face} のデータが空です。visited_faces から削除します。")
                visited_faces.remove(empty_face)

        if target_face < 0:
            # reason = f"探索失敗: 基準面 {base_face}, 探索方向 {search_direction}"
            print(f"スキップ理由: {reason}")
            skip_details.append({"reason": reason, "base_face": base_face, "direction": search_direction})
            # base_face = random.choice(list([face for face in visited_faces if face >= 12]))  # ランダムに基準面を変更
            if target_face != -3:
                # print(f"スキップ理由: {reason}")
                out_of_bounds_faces.append(-target_face)
            skip_count += 1  # スキップされた回数をカウント
            continue

        # 配置成功時のみ更新
        if target_face not in visited_faces:
            visited_faces.add(target_face)
            # if target_face > 11:
                # base_face = target_face  # 次の基準面を更新
        # 配置に成功した面が out_of_bounds_faces に含まれている場合、削除
        if target_face in out_of_bounds_faces:
            out_of_bounds_faces.remove(target_face)
            print(f"面 {target_face} を out_of_bounds_faces から削除しました。")

        # 六角形のみをカウント
        hexagon_visited_count = sum(1 for face in visited_faces if face > 11)

    # 条件を修正
    print("すべての六角形が配置されました。" if hexagon_visited_count >= hexagon_count else "配置が完了しませんでした。")
    print(f"スキップされた回数: {skip_count}")  # スキップされた回数を出力

    # 制限を超えて配置される面のインデックスを表示
    print('制限を超えて配置される面のインデックスを表示')
    print(f'{set(out_of_bounds_faces)=}')
    print('\n')

    # 空のデータが記録されたインデックスのリスト
    print('空のデータが記録されたインデックスのリスト')
    try: 
        print(f'{empty_faces=}') # type: ignore
    except NameError: 
        print('まだ、存在しませんです。続行します。')

    # 残りの五角形を配置
    print("五角形を配置します。")

    # explored_directions を初期化
    explored_directions = {face: set() for face in range(len(rotated_face_data))}

    # counter_pentで試行回数を制限
    count_pent = 0  # 五角形の配置回数をカウント
    while True:
        # すべての方向が探索済みならループを終了
        if all_directions_explored(explored_directions,start_face=0, end_face=12, directions=5):
            print("すべての方向が探索済みです。ループを終了します。")
            break

        # 次の base_face と search_direction を選択
        while True:
            base_face, search_direction = select_next_base_and_direction(development_data, explored_directions)
            if search_direction in [2, 5]:
                break
        print(f"基準面 {base_face}, 探索方向 {search_direction}")

        if base_face is None or search_direction is None:
            print("すべての方向が探索済みです。")
            break

        # 配置が完了した場合、ループを終了
        if len(development_data.keys()) == 32:
            print("すべての面が配置されました。")
            break

        target_face, development_data, reason = process_connected_face(
            development_data,
            rotated_face_data,
            base_face,
            search_direction=search_direction,
            distance_side5=distance_side5,
            distance_side6=distance_side6,
            all_hexagon_done=True,  # 五角形の配置を許可
            visited_faces=visited_faces,
        )

        # 空のデータを確認して削除
        empty_faces = [index for index, data in development_data.items() if data == {}]
        for empty_face in empty_faces:
            del development_data[empty_face]  # 空のデータを削除
            if empty_face in visited_faces:
                print(f"面 {empty_face} のデータが空です。visited_faces から削除します。")
                visited_faces.remove(empty_face)

        if target_face < 0:
            # reason = f"探索失敗: 基準面 {base_face}, 探索方向 {search_direction}"
            print(f"スキップ理由: {reason}")
            skip_details.append({"reason": reason, "base_face": base_face, "direction": search_direction})
            if target_face != -3:
                out_of_bounds_faces.append(-target_face)
            skip_count += 1  # スキップされた回数をカウント
            continue

        # 配置成功時のみ更新
        if target_face not in visited_faces:
            visited_faces.add(target_face)
            # if target_face > 11:
                # base_face = target_face  # 次の基準面を更新
        # 配置に成功した面が out_of_bounds_faces に含まれている場合、削除
        if target_face in out_of_bounds_faces:
            out_of_bounds_faces.remove(target_face)
            print(f"面 {target_face} を out_of_bounds_faces から削除しました。")
        if count_pent >= 15000:
            print(f"五角形の配置回数が上限に達しました。({count_pent=})")
            print("五角形の配置が完了しませんでした。")
            break
        count_pent += 1  # 五角形の配置回数をカウント

    print("すべての五角形が配置されました。")

    # スキップの詳細を出力
    # print("スキップの詳細:")
    # for detail in skip_details:
    #     print(f"理由: {detail['reason']}, 基準面: {detail['base_face']}, 探索方向: {detail['direction']}")

    # スキップの詳細をCSVファイルに保存
    with open("./output/skip_details_log.csv", "w", newline="", encoding="utf-8") as csvfile:
        fieldnames = ["reason", "base_face", "direction"]
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)

        writer.writeheader()  # ヘッダーを書き込む
        writer.writerows(skip_details)  # スキップの詳細を書き込む
    print("スキップの詳細を 'skip_details_log.csv' に保存しました。")
    print(f'スキップ回数: {skip_count}')

    # CSVファイルに出力
    file_name = './output/exploration_status.csv'
    status_data = []
    for face_index, directions in explored_directions.items():
        row = {"face_index": face_index}
        for i in range(6):
            row[f"direction_{i}"] = 'o' if i in directions else ' ' # type: ignore
        status_data.append(row)
    fieldnames = ["face_index"] + [f"direction_{i}" for i in range(6)] # ヘッダーを定義

    data_loader.save_data_to_csv(status_data, file_name, fieldnames=fieldnames, use_google_drive=False)

    print(f"探索状況を '{file_name}' に保存しました。")

    # print("探索状況を 'exploration_status.csv' に保存しました。")

    # 座標の存在状況を 'coordinates_status.csv' に保存する
    # データを準備
    status_data = []
    fieldnames = ["face_index", "has_coordinates"]  # ヘッダーを定義

    for face_index, face_data in development_data.items():
        has_coordinates = "Yes" if "coordinates" in face_data and face_data["coordinates"] else "No"
        status_data.append({"face_index": face_index, "has_coordinates": has_coordinates})

    # CSVファイルに書き出す
    output_file="./output/coordinates_status.csv"
    data_loader.save_data_to_csv(status_data, output_file, fieldnames, use_google_drive=False)
    # print("座標の存在状況を 'coordinates_status.csv' に保存しました。")

    # calculate_angles(rotated_face_data)
    # print("各面の角度を計算しました。")

    # numpy.ndarray をリストに変換して保存
    development_data_serializable = data.convert_ndarray_to_list(development_data)

    # 保存先のファイルパスを指定
    json_save_path = './output/development_data.json'
    
    # JSON形式で保存するコード
    data_loader.save_data_to_json(development_data_serializable, json_save_path, use_google_drive=False)
    print(f"development_data を '{json_save_path}' に保存しました。")

    return development_data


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
