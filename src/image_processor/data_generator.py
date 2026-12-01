'''

'''
import numpy as np

from .coordinate_converter import (  # 座標変換モジュールをインポート
    lonlat2spherical,
    spherical2cartesian,
)


def create_meridians_data(globe_shape_data, longitude_interval=15, latitude_points=3600):
    """
    経度線（子午線）を引くデータを作成する関数

    Args:
        globe_shape_data: 形状データ
        longitude_interval (int, optional): 経度の間隔 (度). Defaults to 15.
        latitude_points (int, optional): 1本の線を描画するための緯度方向の点数. Defaults to 3600.

    Returns:
        np.ndarray: 経度線のデータ
    """
    # 必要なデータを用意する
    face_data = globe_shape_data.projection_data.values()
    plane_equation = [_["plane_equation"] for _ in face_data]
    planar_normal_vectors = [[_['a'], _['b'], _['c']] for _ in plane_equation]
    plane_equations_d = [_['d'] for _ in plane_equation]
    rotation_matrices = [_["transformation_matrix"] for _ in face_data]
    translation_vectors = [_["translation_vector"] for _ in face_data]
    
    # 緯度と経度の線をうつ座標の配列
    num_longitudes = int(360 / longitude_interval) + 1
    longitudes = np.linspace(-180, 180, num_longitudes)
    latitudes = np.linspace(-90, 90, latitude_points)
    parallels = []

    for longitude in longitudes:
        for latitude in latitudes:
            theta, phi = lonlat2spherical(longitude, latitude)
            x, y, z = spherical2cartesian(globe_shape_data.constants['earth_radius'], theta, phi)
            spherical_point = [x, y, z]

            face_distances = [0] * len(planar_normal_vectors)
            for current_face_index in range(len(planar_normal_vectors)):
                face_distances[current_face_index] = -plane_equations_d[current_face_index] / np.dot(planar_normal_vectors[current_face_index], spherical_point)

            face_index = face_distances.index(min([distance for distance in face_distances if distance > 0]))
            transformed_point = (spherical_point @ rotation_matrices[face_index].T) + translation_vectors[face_index]
            parallels.append(transformed_point[:-1])

    return np.array(parallels)


def create_parallels_data(globe_shape_data, latitude_interval=10, longitude_points=3600):
    """
    緯度線（平行線）を引くデータを作成する関数

    Args:
        globe_shape_data: 形状データ
        latitude_interval (int, optional): 緯度の間隔 (度). Defaults to 10.
        longitude_points (int, optional): 1本の線を描画するための経度方向の点数. Defaults to 3600.

    Returns:
        np.ndarray: 緯度線のデータ
    """
    # 必要なデータを用意する
    face_data = globe_shape_data.projection_data.values()
    plane_equation = [_["plane_equation"] for _ in face_data]
    planar_normal_vectors = [[_['a'], _['b'], _['c']] for _ in plane_equation]
    plane_equations_d = [_['d'] for _ in plane_equation]
    rotation_matrices = [_["transformation_matrix"] for _ in face_data]
    translation_vectors = [_["translation_vector"] for _ in face_data]
    
    num_latitudes = int(180 / latitude_interval) + 1
    longitudes = np.linspace(-180, 180, longitude_points)
    latitudes = np.linspace(-90, 90, num_latitudes)
    meridians = []

    for longitude in longitudes:
        for latitude in latitudes:
            theta, phi = lonlat2spherical(longitude, latitude)
            x, y, z = spherical2cartesian(globe_shape_data.constants['earth_radius'], theta, phi)
            spherical_point = [x, y, z]

            face_distances = [0] * len(planar_normal_vectors)
            for current_face_index in range(len(planar_normal_vectors)):
                face_distances[current_face_index] = -plane_equations_d[current_face_index] / np.dot(planar_normal_vectors[current_face_index], spherical_point)

            face_index = face_distances.index(min([distance for distance in face_distances if distance > 0]))
            transformed_point = (spherical_point @ rotation_matrices[face_index].T) + translation_vectors[face_index]
            meridians.append(transformed_point[:-1])

    return np.array(meridians)
