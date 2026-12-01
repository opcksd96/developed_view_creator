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
    各平面を展開図面に展開するための、回転行列と平行移動ベクトルを計算する関数

    Args:
        vertices (list): 頂点座標のリスト
        faces (list): 面の頂点インデックスのリスト
        development_data (dict): 展開図面のデータ (face_indexをキーとし、'coordinates'に2D座標情報を持つ)

    Returns:
        tuple: 回転行列の辞書と平行移動ベクトルの辞書
    """
    rotation_matrices = {}
    translation_vectors = {}

    for face_index, face in enumerate(faces):
        if face_index not in development_data:
            # 展開データに存在しない面はスキップ
            continue

        # 元の面の座標 (3D)
        original_face = np.array([vertices[i] for i in face])

        # 対応する展開後の座標 (2Dを3DのZ=0平面として扱う)
        # development_data[face_index]["coordinates"] は [v_idx, x, y, (optional z)] を想定
        target_coords = []
        for coord in development_data[face_index]["coordinates"]:
            if len(coord) == 3:
                target_coords.append([coord[0], coord[1], coord[2], 0.0])
            elif len(coord) >= 4:
                target_coords.append([coord[0], coord[1], coord[2], coord[3]])
        
        # 頂点の順序を3D面(face)のインデックス順に揃える
        target_face_sorted = sorted(target_coords, key=lambda x: face.index(int(x[0])))
        target_face = np.array(target_face_sorted)

        # ターゲットの座標(x, y, z)部分を抽出
        target_points = target_face[:, 1:4]

        # 回転行列 A を計算
        rotation_matrix = compute_rotation_matrix(original_face, target_points)

        # 平行移動ベクトル X を計算
        translation_vector = compute_translation_vector(original_face, target_points, rotation_matrix)

        # 辞書に格納 (シリアライズしやすいようにリスト化)
        rotation_matrices[face_index] = rotation_matrix.tolist()
        translation_vectors[face_index] = translation_vector.tolist()

    return rotation_matrices, translation_vectors
