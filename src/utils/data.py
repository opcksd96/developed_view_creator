'''
このファイルには、主に、globe_shape_dataの中身を操作する関数群が入っています。
'''
import numpy as np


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


def convert_ndarray_to_list(data):
    if isinstance(data, np.ndarray):
        return data.tolist()
    elif isinstance(data, dict):
        return {key: convert_ndarray_to_list(value) for key, value in data.items()}
    elif isinstance(data, list):
        return [convert_ndarray_to_list(item) for item in data]
    else:
        return data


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

