'''

'''
import numpy as np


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
