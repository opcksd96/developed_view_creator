'''
このファイルには、おもに画面表示に関する関数群が入っています。
'''
import numpy as np
import pandas as pd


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

