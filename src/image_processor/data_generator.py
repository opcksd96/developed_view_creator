'''

'''
import numpy as np
from .coordinate_converter import lonlat2spherical, spherical2cartesian  # 座標変換モジュールをインポート


def create_parallels_data(globe_shape_data, longitude_step=15, latitude_points=3600):
    """
    経度線を引くデータを作成する関数

    Args:
        earth_radius (float): 地球の半径
        longitude_step (int, optional): 経度のステップ (度). Defaults to 15.
        latitude_points (int, optional): 緯度の点数. Defaults to 3600.

    Returns:
        np.ndarray: 経度線のデータ
    """
    # 必要なデータを用意する
    face_data = globe_shape_data['projection_data'].values()
    plane_equation = [_["plane_equation"] for _ in face_data]
    planar_normal_vectors = [[_['a'], _['b'], _['c']] for _ in plane_equation]
    plane_equations_d = [_['d'] for _ in plane_equation]
    rotation_matrices = [_["transformation_matrix"] for _ in face_data]
    translation_vectors = [_["translation_vector"] for _ in face_data]
    
    # 緯度と経度の線をうつ座標の配列
    longitudes = np.linspace(-180, 180, longitude_step)
    latitudes = np.linspace(-90, 90, latitude_points)
    parallels = []

    for longitude in longitudes:
        for latitude in latitudes:
            theta, phi = lonlat2spherical(longitude, latitude)
            x, y, z = spherical2cartesian(globe_shape_data['constants']['earth_radius'], theta, phi)
            spherical_point = [x, y, z]

            face_distances = [0] * 32
            for current_face_index in range(32):  # face_index を current_face_index に変更
                
                face_distances[current_face_index] = -plane_equations_d[current_face_index] / np.dot(planar_normal_vectors[current_face_index], spherical_point)

            face_index = face_distances.index(min([distance for distance in face_distances if distance > 0]))
            transformed_point = (spherical_point @ rotation_matrices[face_index].T) + translation_vectors[face_index]
            parallels.append(transformed_point[:-1])

    return np.array(parallels)


def create_meridians_data(globe_shape_data, latitude_step=20, longitude_points=3600):
    """
    緯度線を引くデータを作成する関数

    Args:
        earth_radius (float): 地球の半径
        latitude_step (int, optional): 緯度のステップ (度). Defaults to 20.
        longitude_points (int, optional): 経度の点数. Defaults to 3600.

    Returns:
        np.ndarray: 緯度線のデータ
    """
    # 必要なデータを用意する
    face_data = globe_shape_data['projection_data'].values()
    plane_equation = [_["plane_equation"] for _ in face_data]
    planar_normal_vectors = [[_['a'], _['b'], _['c']] for _ in plane_equation]
    plane_equations_d = [_['d'] for _ in plane_equation]
    rotation_matrices = [_["transformation_matrix"] for _ in face_data]
    translation_vectors = [_["translation_vector"] for _ in face_data]
    
    longitudes = np.linspace(-180, 180, longitude_points)
    latitudes = np.linspace(-90, 90, latitude_step)
    meridians = []

    for longitude in longitudes:
        for latitude in latitudes:
            theta, phi = lonlat2spherical(longitude, latitude)
            x, y, z = spherical2cartesian(globe_shape_data['constants']['earth_radius'], theta, phi)
            spherical_point = [x, y, z]

            face_distances = [0] * 32
            for current_face_index in range(32):  # face_index を current_face_index に変更
                face_distances[current_face_index] = -plane_equations_d[current_face_index] / np.dot(planar_normal_vectors[current_face_index], spherical_point)

            face_index = face_distances.index(min([distance for distance in face_distances if distance > 0]))
            transformed_point = (spherical_point @ rotation_matrices[face_index].T) + translation_vectors[face_index]
            meridians.append(transformed_point[:-1])

    return np.array(meridians)
