'''

'''
import numpy as np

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