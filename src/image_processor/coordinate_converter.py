'''

'''
import numpy as np

def lonlat2spherical(longitude, latitude):
    '''
    経度、緯度を球面座標に変換する関数

    経度、緯度を、半径1の球面座標(theta, phi)に変換します。
    角度はラジアンで表されます。
    注意: WGS84楕円体上ではありません。

    >>> theta, phi = lonlat2spherical(179, 89)
    >>> 'theta={:.6f}, phi={:.6f}'.format(theta, phi)
    'theta=0.017453, phi=3.124139'
    '''
    theta_deg = 90 - latitude
    phi_deg = longitude
    # print(lon)
    if longitude < 0: 
        phi_deg = longitude + 360
    theta = np.radians(theta_deg)
    phi = np.radians(phi_deg)
    return theta, phi


def spherical2cartesian(r, theta, phi):
    '''
    球面座標を直交座標に変換する関数

    球面座標(r, theta, phi)を直交座標(x, y, z)に変換します。
    入力角度はラジアンで、出力は単位ベクトルとして返されます。

    Note that numba doesn't speed this one up.

    >>> spherical2cartesian(np.pi/2, np.pi)
    (-1.0, 1.2246467991473532e-16, 6.123233995736766e-17)
    '''
    x = r * np.sin(theta) * np.cos(phi)
    y = r * np.sin(theta) * np.sin(phi)
    z = r * np.cos(theta)
    return x, y, z


def lonlat2dymax(globe_shape_data, longitude, latitude):
    """
    経度、緯度をDymaxion投影座標に変換する関数

    経度、緯度を、Dymaxion投影座標(x, y)に変換します。

    Args:
        longitude (float): 経度 (度)
        latitude (float): 緯度 (度)

    Returns:
        tuple: Dymaxion投影座標(x, y)
    """
    # 必要なデータを用意する
    face_data = globe_shape_data['projection_data'].values()
    plane_equation = [_["plane_equation"] for _ in face_data]
    planar_normal_vectors = [[_['a'], _['b'], _['c']] for _ in plane_equation]
    plane_equations_d = [_['d'] for _ in plane_equation]
    rotation_matrices = [_["transformation_matrix"] for _ in face_data]
    translation_vectors = [_["translation_vector"] for _ in face_data]

    theta, phi = lonlat2spherical(longitude, latitude)
    x, y, z = spherical2cartesian(globe_shape_data['constants']['earth_radius'], theta, phi)
    point = [x, y, z]
    face_distances = [0] * 32  # face_distances を初期化
    for k in range(32):
        face_distances[k] = -plane_equations_d[k] / np.dot(planar_normal_vectors[k], point)
    # print(face_distances)
    # print([p for p in face_distances if p > 0])
    face_index = face_distances.index(min([_ for _ in face_distances if _ > 0]))
    # face_index = face_distances.index(min([abs(p) for p in face_distances]))
    # Point
    
    # transformed_face = (original_face @ A.T) + X
    dest_point = (point @ rotation_matrices[face_index].T) + translation_vectors[face_index]

    return dest_point[:-1]
