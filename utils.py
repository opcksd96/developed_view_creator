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
export_exploration_status_to_csv() : 探索状況をCSVに出力する関数
print_center_coordinates() : 中心座標をフォーマットして表示する関数
print_vertex_indices() : 頂点インデックスをリスト形式で表示する関数
print_coordinates_as_dataframe() : 座標を DataFrame 形式で表示する関数
print_development_data() : development_data[target_face] を表示する関数
'''
import os
import csv
import pickle
import numpy as np
import pandas as pd


# ----------------------------------------------------------------------------------------------------------------------
# 2. データの読み込み
# ----------------------------------------------------------------------------------------------------------------------
# データを読み込みます。
def load_data_from_pickle(file_name, use_google_drive=True):
    """
    Google Driveまたはローカルからデータをロードする関数。

    Args:
        file_name (str): ロードするファイル名（拡張子を含む）.
        use_google_drive (bool, optional): Google Driveを使用するかどうか。Defaults to True.

    Returns:
        object: ロードされたデータ。
    """
    if use_google_drive:
        from google.colab import drive # type: ignore
        try:  # すでにマウントされている場合はスキップ
            drive.mount('/content/drive', force_remount=False)
        except ValueError:
            pass
        file_path = os.path.join('/content/drive/MyDrive', file_name)
    else:
        file_path = file_name

    try:
        with open(file_path, 'rb') as f:
            data = pickle.load(f)
        print(f"{file_name} を読み込みました。")
        return data
    except FileNotFoundError:
        print(f"Error: ファイル '{file_path}' が見つかりません。")
        return None

def save_data_to_pickle(data, file_name, use_google_drive=True):
    """データをpickleファイルに保存する関数

    Args:
        data (Any): 保存するデータ
        file_name (str): ファイル名（拡張子を含む）
        use_google_drive (bool, optional): Google Driveを使用するかどうか。Defaults to True.
    """
    if use_google_drive:
        from google.colab import drive # type: ignore
        try:  # すでにマウントされている場合はスキップ
            drive.mount('/content/drive', force_remount=False)
        except ValueError:
            pass
        file_path = os.path.join('/content/drive/MyDrive', file_name)
    else:
        file_path = file_name

    try:
        with open(file_path, 'wb') as f:
            pickle.dump(data, f)
        print(f"{file_name} にデータを保存しました。")
    except Exception as e:
        print(f"Error: データの保存に失敗しました - {e}")


def cartesian_to_spherical(x, y, z):
    """
    直交座標を球面座標に変換する関数。

    Args:
        x (float): x 座標。
        y (float): y 座標。
        z (float): z 座標。

    Returns:
        tuple: 球面座標 (r, theta, phi, u, v)。
        r    : 半径。
        theta: 天頂角 (0 <= theta <= pi)。
        phi  : 方位角 (0 <= phi < 2pi)。
        u    : 経度 (度)。
        v    : 緯度 (度)。
    """
    r = np.sqrt(x**2 + y**2 + z**2)  # 動径を計算
    theta = np.arccos(z / r)         # 天頂角を計算 (ラジアン)
    v = np.degrees(np.arcsin(z / r)) # 緯度を計算 (度)
    phi = np.arctan2(y, x)           # 方位角を計算 (ラジアン)
    u = np.degrees(phi)              # 経度を計算 (度)

    return r, theta, phi, u, v

def cartesian_to_polar(x, y):
    """
    直交座標を極座標に変換する関数。

    Args:
        x (float): x 座標。
        y (float): y 座標。

    Returns:
        tuple: 極座標 (r, theta)。
            r: 半径。
            theta: 角度 (0 <= theta < 2pi)。
    """
    r = np.sqrt(x**2 + y**2)
    theta = np.arctan2(y, x)

    return r, theta

def spherical2lonlat(theta, phi):
    '''
    球面座標を経度(u or longitude)、緯度(v or latitude)に変換する関数

    球面座標(theta, phi)を、経度(u or longitude)、緯度(v or latitude)に変換します。

    
    Args:
        theta: 球面座標の極角（ラジアン）
        phi: 球面座標の方位角（ラジアン）
    
    Returns:
        座標 (経度、緯度) のタプル（度）
    注意: WGS84楕円体上ではありません。

    >>> theta, phi = spherical2lonlat(theta=0.017453, phi=3.124139)
    >>> 'theta={:.6f}, phi={:.6f}'.format(theta, phi)
    'u or longitude = 179, v or latitude = 89'
    '''
    # 球面座標を直交座標に変換
    x = theta * np.cos(phi)
    y = theta * np.sin(phi)
    
    # 直交座標から経度と緯度を計算
    # ラジアンで計算して、精度の低下を避ける
    u = np.atan2(y, x)  # -π から π の範囲内
    v = np.asin(theta)      # -π/2 から π/2 の範囲内
    
    # 結果を度に変換（必要であれば）
    if True:  # このフラグを False にするとラジアンで返すことができます
        u *= (180 / np.pi)
        v *= (180 / np.pi)

    return u, v  # 経度、緯度


def set_near_zero_to_zero(num, threshold=1e-10):
    """
    数値を受け取り、e-10オーダー以下であれば0.0を返す関数

    Args:
        num (int, float, np.int64, np.float64): 数値
        threshold (float, optional): 閾値. Defaults to 1e-10.

    Returns:
        int or float: 変換後の数値
    """

    if isinstance(num, (int, float, np.int64, np.float64)): # type: ignore
        if abs(num) <= threshold:  # 絶対値が閾値以下であれば
            return 0.0 if isinstance(num, (float, np.float64)) else 0  # type: ignore # 元の型に応じて0.0または0を返す
        else:
            return num  # 閾値以上であればそのまま返す
    else:
        raise TypeError(f"Unexpected type: {type(num)}")  # 予期しない型の場合はエラーを発生させる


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

def get_face_type(globe_shape_data, face_index):
    """
    globe_shape_data から指定された面の face_type を取得する関数。

    Args:
        globe_shape_data (dict): 地球儀形状データ。
        face_index (int): 面のインデックス。

    Returns:
        str: 面のタイプ ('pentagon' または 'hexagon').
    """
    return globe_shape_data['projection_data'][face_index]['face_type']

def get_face_indices(globe_shape_data, face_index):
    """
    globe_shape_data から指定された面の indices を取得する関数。

    Args:
        globe_shape_data (dict): 地球儀形状データ。
        face_index (int): 面のインデックス。

    Returns:
        list: 面の頂点インデックスのリスト。
    """
    return globe_shape_data['faces'][face_index]

def get_face_vertices_data(globe_shape_data, face_index, vertex_index=None, vertex_key=None, dimension=3):
    """
    globe_shape_data から指定された面の頂点データ (インデックスと座標) を取得する関数。
    3Dまたは2D座標を指定できます。

    Args:
        globe_shape_data (dict): 地球儀形状データ。
        face_index (int): 面のインデックス。
        vertex_index (int, optional): 頂点のインデックス. Defaults to None.
        vertex_key (int, optional): indices 内の頂点のインデックス番号. Defaults to None.
        dimension (int, optional): 座標の次元 (3 or 2). Defaults to 3.

    Returns:
        list: 頂点データのリスト. [{'index': n, 'coordinates': [x,y,z], 'coordinates_polar': [r, theta, phi]}...]
                                または [{'index': n, 'coordinates': [x,y,z]}...] の形式

    Raises:
        TypeError: vertex_index と vertex_key の両方が指定された場合
        ValueError: vertex_index または vertex_key が無効な値の場合
    """
    face_data = globe_shape_data['projection_data'][face_index]

    # dimension に応じて vertices を設定
    vertices = face_data['vertices3d'] if dimension == 3 else face_data['vertices2d']

    if vertex_index is not None and vertex_key is not None:
        raise TypeError("vertex_index と vertex_key は同時に指定できません。")

    if vertex_index is not None:
        # vertex_index が指定されている場合
        if vertex_index in vertices:
            vertex_data = vertices[vertex_index]
            coordinates = [vertex_data['x'], vertex_data['y'], vertex_data['z']]
            return [{'index': vertex_index, 'coordinates': coordinates}]
        else:
            raise ValueError(f"面 {face_index} に頂点インデックス {vertex_index} が見つかりません。")

    elif vertex_key is not None:
        # vertex_key が指定されている場合
        try:
            vertex_index_from_key = face_data['indices'][vertex_key]
            vertex_data = vertices[vertex_index_from_key]
            coordinates = [vertex_data['x'], vertex_data['y'], vertex_data['z']]
            return [{'index': vertex_index_from_key, 'coordinates': coordinates}]
        except IndexError:
            raise IndexError(f"面 {face_index} の indices に {vertex_key} 番目の要素が存在しません。")

    else:
        # vertex_index も vertex_key も指定されていない場合、すべての頂点データを返します
        vertices_data = []
        for key, vertex_data in vertices.items():  # vertices を使用
            vertex_index = key
            coordinates = [vertex_data['x'], vertex_data['y'], vertex_data['z']]
            # 2D の場合でも z 座標は vertices2d から取得
            coordinates_polar = [vertex_data['r'], vertex_data['theta'], vertex_data.get('phi', 0)]  # 2D の場合は phi がない可能性があるので、デフォルト値 0 を設定
            vertices_data.append({'index': vertex_index, 'coordinates': coordinates, 'coordinates_polar': coordinates_polar})
        return vertices_data

def get_face_vertices_data_polar(globe_shape_data, face_index):
    """
    globe_shape_data から指定された面の頂点データを極座標形式で取得する関数。
    [{'index': n, 'polar_coordinates': [r, theta, phi]}...] の形式のリストを返します。
    """
    face_data = globe_shape_data['projection_data'][face_index]
    vertices3d = face_data['vertices3d']
    vertices_data = []
    for key, vertex_data in vertices3d.items():
        vertex_index = key  # キーを頂点インデックスとして使用
        polar_coordinates = [vertex_data['r'], vertex_data['theta'], vertex_data['phi']]
        vertices_data.append({'index': vertex_index, 'polar_coordinates': polar_coordinates})
    return vertices_data

def get_face_vertices_3d(globe_shape_data, face_index):
    """
    globe_shape_data から指定された面の3D座標の頂点リストを取得する関数。
    [{'index': n, 'coordinates': [x, y, z]}, ...] の形式のリストを返します。
    """
    face_data = globe_shape_data['projection_data'][face_index]
    vertices3d = face_data['vertices3d']
    vertices_3d = []
    for key, vertex_data in vertices3d.items():
        vertex_index = key  # キーを頂点インデックスとして使用
        coordinates = [vertex_data['x'], vertex_data['y'], vertex_data['z']]
        vertices_3d.append({'index': vertex_index, 'coordinates': coordinates})
    return vertices_3d

def get_face_vertices_2d(globe_shape_data, face_index):
    """
    globe_shape_data から指定された面の2D座標の頂点リストを取得する関数。
    [{'index': n, 'coordinates': [x, y, z]}, ...] の形式のリストを返します。
    """
    face_data = globe_shape_data['projection_data'][face_index]
    vertices2d = face_data['vertices2d']
    vertices_2d = []
    for key, vertex_data in vertices2d.items():
        vertex_index = key  # キーを頂点インデックスとして使用
        coordinates = [vertex_data['x'], vertex_data['y'], vertex_data['z']]
        vertices_2d.append({'index': vertex_index, 'coordinates': coordinates})
    return vertices_2d

def get_plane_equation_coefficients(globe_shape_data, face_index):
    """
    globe_shape_data から指定された面の平面方程式の係数を取得する関数。
    [a, b, c, d] の形式のリストを返します。
    """
    face_data = globe_shape_data['projection_data'][face_index]
    return face_data['plane_equation']  # 修正箇所: plane_equation を使用

def get_face_normal_vector(globe_shape_data, face_index):
    """
    globe_shape_data から指定された面の法線ベクトルを取得する関数。

    Args:
        globe_shape_data (dict): 地球儀形状データ。
        face_index (int): 面のインデックス。

    Returns:
        list: 法線ベクトル [a, b, c]。
    """
    plane_equation = globe_shape_data['projection_data'][face_index]['plane_equation']
    # Access elements by key instead of slicing
    return [plane_equation['a'], plane_equation['b'], plane_equation['c']]

def get_plane_equation_d(globe_shape_data, face_index):
    """
    globe_shape_data から指定された面の平面方程式の定数項 d を取得する関数。

    Args:
        globe_shape_data (dict): 地球儀形状データ。
        face_index (int): 面のインデックス。

    Returns:
        float: 平面方程式の定数項 d。
    """
    plane_equation = globe_shape_data['projection_data'][face_index]['plane_equation']
    return plane_equation['d']  # 'd' キーでアクセスして定数項を取得

def get_transformation_matrix(globe_shape_data, face_index):
    """
    globe_shape_data から指定された面の回転行列を取得する関数。
    回転行列 (3x3 NumPy配列) を返します。
    """
    face_data = globe_shape_data['projection_data'][face_index]
    return face_data['transformation_matrix']  # 回転行列を返す

def get_translation_vector(globe_shape_data, face_index):
    """
    globe_shape_data から指定された面の平行移動ベクトルを取得する関数。
    平行移動ベクトル (3要素のNumPy配列) を返します。
    """
    face_data = globe_shape_data['projection_data'][face_index]
    return face_data['translation_vector']  # 平行移動ベクトルを返す

def get_face_center3d(globe_shape_data, face_index):
    """
    globe_shape_data から指定された面の中心座標 (3次元) を取得する関数。
    [x, y, z] 形式のリストを返します。
    """
    face_data = globe_shape_data['projection_data'][face_index]  # face_index を使って面のデータを取得
    center_data = face_data["center3d"]  # 辞書形式のデータを取得
    return [center_data["x"], center_data["y"], center_data["z"]]  # [x, y, z] の形式で返す

def get_face_center2d(globe_shape_data, face_index):
    """
    globe_shape_data から指定された面の中心座標 (2次元) を取得する関数。
    [x, y] 形式のリストを返します。
    """
    face_data = globe_shape_data['projection_data'][face_index]  # face_index を使って面のデータを取得
    center_data = face_data["center2d"]  # 辞書形式のデータを取得
    return [center_data["x"], center_data["y"], center_data["z"]]  # [x, y] の形式で返す

def get_edge_vector(globe_shape_data, face_index, vertex_key1=None, vertex_key2=None, vertex_index1=None, vertex_index2=None, dimension=3):
    """
    globe_shape_data から指定された面の指定された2つの頂点を結ぶ辺のベクトルを取得する関数。
    3Dまたは2D座標を指定できます。

    Args:
        globe_shape_data (dict): 地球儀形状データ。
        face_index (int): 面のインデックス。
        vertex_key1 (int, optional): 始点の頂点のインデックス番号 (vertex_key を使用する場合). Defaults to None.
        vertex_key2 (int, optional): 終点の頂点のインデックス番号 (vertex_key を使用する場合). Defaults to None.
        vertex_index1 (int, optional): 始点の頂点のインデックス (vertex_index を使用する場合). Defaults to None.
        vertex_index2 (int, optional): 終点の頂点のインデックス (vertex_index を使用する場合). Defaults to None.
        dimension (int, optional): 座標の次元 (3 or 2). Defaults to 3.

    Returns:
        numpy.ndarray: 辺のベクトル。
    """

    # vertex_key を使用する場合
    if vertex_key1 is not None:
        vertex1_data = get_face_vertices_data(globe_shape_data, face_index, vertex_key=vertex_key1, dimension=dimension)
    # vertex_index を使用する場合
    elif vertex_index1 is not None:
        vertex1_data = get_face_vertices_data(globe_shape_data, face_index, vertex_index=vertex_index1, dimension=dimension)
    else:
        raise ValueError("vertex_key1 または vertex_index1 のいずれかを指定してください。")

    # vertex_key を使用する場合
    if vertex_key2 is not None:
        vertex2_data = get_face_vertices_data(globe_shape_data, face_index, vertex_key=vertex_key2, dimension=dimension)
    # vertex_index を使用する場合
    elif vertex_index2 is not None:
        vertex2_data = get_face_vertices_data(globe_shape_data, face_index, vertex_index=vertex_index2, dimension=dimension)
    else:
        raise ValueError("vertex_key2 または vertex_index2 のいずれかを指定してください。")

    # 頂点座標を取得
    vertex1_coords = vertex1_data[0]['coordinates']
    vertex2_coords = vertex2_data[0]['coordinates']


    # 辺のベクトルを計算
    edge_vector = np.array(vertex2_coords) - np.array(vertex1_coords)

    return edge_vector

def get_earth_radius(globe_shape_data):
    """
    globe_shape_data から地球の半径を取得する関数。
    """
    # constant_data から earth_radius を取得するように変更
    return globe_shape_data['constant']['earth_radius']

def get_distance_side5(globe_shape_data):
    """
    globe_shape_data から五角形の辺の長さを取得する関数。
    """
    return globe_shape_data['constant']['distance_side5']

def get_distance_side6(globe_shape_data):
    """
    globe_shape_data から六角形の辺の長さを取得する関数。
    """
    return globe_shape_data['constant']['distance_side6']

def get_face_radius_pentagon(globe_shape_data):
    """
    globe_shape_data から五角形の外接円の半径を取得する関数。
    """
    return globe_shape_data['constant']['face_radius_pentagon']

def get_face_radius_hexagon(globe_shape_data):
    """
    globe_shape_data から六角形の外接円の半径を取得する関数。
    """
    return globe_shape_data['constant']['face_radius_hexagon']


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
        "earth_radius": set_near_zero_to_zero(earth_radius),  # 地球(儀)の半径
        "inner_radius_pentagon": set_near_zero_to_zero(distance_side5),  # 正五角形の面の中心から辺までの距離（旧: distance_side5)
        "inner_radius_hexagon": set_near_zero_to_zero(distance_side6),  # 正六角形の面の中心から辺までの距離（旧: distance_side6)
        "outer_radius_pentagon": set_near_zero_to_zero(face_radius_pentagon),  # 正五角形の面の中心から頂点までの距離(旧: face_)
        "outer_radius_hexagon": set_near_zero_to_zero(face_radius_hexagon)  # 正六角形の面の中心から頂点までの距離(旧: face_)
    }





def print_center_coordinates(center, message="計算された中心座標"):
    """
    中心座標をフォーマットして表示する関数。

    Args:
        center (array-like): 中心座標 (x, y) の配列またはリスト。
        message (str): 表示するメッセージ（デフォルトは "計算された中心座標"）。
    """
    formatted_center = f"{message}: ({center[0]:.6f}, {center[1]:.6f})"
    print(formatted_center)


def print_vertex_indices(target_face_data, message="頂点インデックス:"):
    """
    development_data[target_face] の頂点インデックスをリスト形式で表示する関数。

    Args:
        target_face_data (dict): 対象面のデータ（辞書型）。
        message (str): 表示するメッセージ（デフォルトは "頂点インデックス:"）。

    Returns:
        None
    """
    # 頂点インデックスを抽出
    vertex_indices = [int(coord[0]) for coord in target_face_data['coordinates']]
    
    # メッセージと頂点インデックスを表示
    print(f"{message} {vertex_indices}")


def print_coordinates_as_dataframe(coordinates, center=None, message="頂点インデックス:"):
    """
    coordinates を Pandas DataFrame の形式で表示する関数。

    Args:
        coordinates (list): 各頂点のインデックスと座標のリスト。
                            例: [[0, x1, y1], [1, x2, y2], ...]
        center (list or array): 中心座標 (x, y) のリストまたは配列（デフォルトは None）。
        message (str): 表示するメッセージ（デフォルトは "頂点インデックス:"）。

    Returns:
        None
    """
    # メッセージを表示
    print(message)

    # DataFrame を作成
    df = pd.DataFrame(coordinates, columns=["index", "x", "y"])
    
    # index 列を整数型に変換
    df["index"] = df["index"].astype(int)

    # 中心座標が指定されている場合、角度を計算して追加
    if center is not None:
        center = np.array(center)
        angles_deg = []
        for coord in coordinates:
            vertex = np.array(coord[1:])  # 頂点の x, y 座標
            angle_rad = np.atan2(vertex[1] - center[1], vertex[0] - center[0])  # ラジアン
            angle_deg = np.degrees(angle_rad)  # 度に変換
            angle_deg = angle_deg if angle_deg >= 0 else angle_deg + 360  # 0～360°に変換
            angles_deg.append(angle_deg)
        df["angle_deg"] = angles_deg  # 角度を追加

    # DataFrame を表示
    print(df)


def print_development_data(target_face_data, message="対象面のデータ:"):
    """
    development_data[target_face] を表示する関数。

    Args:
        target_face_data (dict): 対象面のデータ（辞書型）。
        message (str): 表示するメッセージ（デフォルトは "対象面のデータ:"）。

    Returns:
        None
    """
    # メッセージを表示
    print(message)

    # 基本情報を表示
    print(f"中心座標: {target_face_data['center']}")

    # 頂点座標を DataFrame 形式で表示
    print_coordinates_as_dataframe(target_face_data['coordinates'], message="頂点座標:")





def export_coordinates_status(development_data, output_file="coordinates_status.csv"):
    """
    development_dataの各面について、coordinatesが存在するかどうかをCSVに出力する関数。

    Args:
        development_data (dict): 展開図のデータ。
        output_file (str): 出力するCSVファイル名（デフォルトは "coordinates_status.csv"）。
    """
    # ヘッダーを定義
    fieldnames = ["face_index", "has_coordinates"]

    # CSVファイルに書き込み
    with open(output_file, "w", newline="", encoding="utf-8") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()  # ヘッダーを書き込む

        # 各面のcoordinatesの存在状況を記録
        for face_index, face_data in development_data.items():
            has_coordinates = "Yes" if "coordinates" in face_data and face_data["coordinates"] else "No"
            writer.writerow({"face_index": face_index, "has_coordinates": has_coordinates})

    print(f"coordinatesの存在状況を '{output_file}' に保存しました。")


def calculate_angles(rotated_face_data):
    """
    各面の中心と頂点を結んだ線分がx軸となす角を計算して表示する関数。

    Args:
        rotated_face_data (dict): 各面のデータを含む辞書。
    """
    for face_index, face_data in rotated_face_data.items():
        print(f"Face {face_index}:")
        center = np.array(face_data['center'])
        coordinates = np.array(face_data['coordinates'])

        for coord in coordinates:
            vertex = np.array(coord[1:])  # 頂点のx, y座標
            angle_rad = np.atan2(vertex[1] - center[1], vertex[0] - center[0])  # ラジアン
            angle_deg = np.degrees(angle_rad)  # 度に変換
            angle_deg = angle_deg if angle_deg >= 0 else angle_deg + 360  # 0～360°に変換

            print(f"  Vertex {int(coord[0])}: Angle (radians) = {angle_rad:.6f}, Angle (degrees) = {angle_deg:.2f}")
        print()


def export_exploration_status_to_csv(explored_directions, output_file="exploration_status.csv"):
    """
    各面の各方向の探索状況をCSVファイルに出力する関数。

    Args:
        explored_directions (dict): 各面の探索済み方向を記録する辞書。
                                    例: {0: {0, 1}, 1: {2, 3}, ...}
        output_file (str): 出力するCSVファイル名（デフォルトは "exploration_status.csv"）。
    """
    import csv

    # ヘッダーを定義
    fieldnames = ["face_index"] + [f"direction_{i}" for i in range(6)]

    # CSVファイルに書き込み
    with open(output_file, "w", newline="", encoding="utf-8") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()  # ヘッダーを書き込む

        # 各面の探索状況を記録
        for face_index, directions in explored_directions.items():
            row = {"face_index": face_index}
            for i in range(6):
                row[f"direction_{i}"] = 'o' if i in directions else ' '
            writer.writerow(row)

    print(f"探索状況を '{output_file}' に保存しました。")


def convert_ndarray_to_list(data):
    if isinstance(data, np.ndarray):
        return data.tolist()
    elif isinstance(data, dict):
        return {key: convert_ndarray_to_list(value) for key, value in data.items()}
    elif isinstance(data, list):
        return [convert_ndarray_to_list(item) for item in data]
    else:
        return data





def create_adjacency_data_by_intersection_ordered_revised(face_data):
    """
    face_data から adjacency_data を作成する関数 (積集合を用いた方法、探索の順番を維持、修正版)
    指定された頂点ペアの順番で隣接面を探索
    すべての面を探索対象とする

    Args:
        face_data (dict): face_data 辞書

    Returns:
        dict: adjacency_data 辞書
    """

    adjacency_data = {}
    for face_index1 in range(len(face_data['faces'])):
        adjacency_data[face_index1] = []
        indices1 = face_data['faces'][face_index1]  # 現在の面の頂点インデックス

        # 頂点ペアの順番で隣接面を探索
        for i in range(len(indices1)):
            v1 = indices1[i]
            v2 = indices1[(i + 1) % len(indices1)]  # 次の頂点 (最後の頂点は最初の頂点と繋がる)
            edge_set = {v1, v2}  # 頂点ペアを集合に変換

            # 他のすべての面を調べる
            for face_index2 in range(len(face_data['faces'])):
                if face_index1 != face_index2:
                    indices2 = set(face_data['faces'][face_index2])  # 比較対象の面の頂点インデックス (集合に変換)

                    # 頂点ペアが他の面に含まれていれば、隣接していると判定
                    if edge_set.issubset(indices2):
                        adjacency_data[face_index1].append(face_index2)
                        break  # 隣接する面が見つかったらループを抜ける

    return adjacency_data
