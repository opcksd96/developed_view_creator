'''
このファイルには、おもにglobe_shape_dataから、
データを取得する関数群が入っています。
'''
import numpy as np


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

