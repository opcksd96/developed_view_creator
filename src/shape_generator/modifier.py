'''

'''
import numpy as np

# Unused imports removed
# from utils.geometry import cartesian_to_polar


def rotate_sphere_to_pole(vertices, target_lat, target_lon, pole_type='south'):
    """
    指定された緯度経度 (target_lat, target_lon) が南極 (または北極) に来るように
    全頂点を回転させます。
    """
    # ターゲット座標をラジアンに変換
    phi = np.radians(target_lon)
    theta = np.radians(90.0 - target_lat)
    
    # ターゲット地点の3Dベクトル (単位球上)
    # x = sin(theta)cos(phi), y = sin(theta)sin(phi), z = cos(theta)
    target_vec = np.array([
        np.sin(theta) * np.cos(phi),
        np.sin(theta) * np.sin(phi),
        np.cos(theta)
    ])
    
    # 目的地 (南極なら [0, 0, -1], 北極なら [0, 0, 1])
    dest_vec = np.array([0.0, 0.0, -1.0]) if pole_type == 'south' else np.array([0.0, 0.0, 1.0])
    
    # target_vec を dest_vec に重ねる回転行列を求める (ロドリゲスの回転公式)
    v = np.cross(target_vec, dest_vec)
    s = np.linalg.norm(v)
    c = np.dot(target_vec, dest_vec)
    
    if s < 1e-10:
        # すでに重なっているか、真逆
        if c > 0:
            rot_matrix = np.eye(3)
        else:
            # 180度回転 (X軸周り)
            rot_matrix = np.array([[1,0,0],[0,-1,0],[0,0,-1]])
    else:
        vx = np.array([
            [0, -v[2], v[1]],
            [v[2], 0, -v[0]],
            [-v[1], v[0], 0]
        ])
        rot_matrix = np.eye(3) + vx + (vx @ vx) * ((1 - c) / (s**2))
        
    # rot_matrix maps target_vec to dest_vec.
    rotated_vertices = [np.dot(rot_matrix, v).tolist() for v in vertices]
    return rotated_vertices

def get_rotation_matrix_to_pole(target_lat, target_lon, pole_type='south'):
    phi = np.radians(target_lon)
    theta = np.radians(90.0 - target_lat)
    target_vec = np.array([
        np.sin(theta) * np.cos(phi),
        np.sin(theta) * np.sin(phi),
        np.cos(theta)
    ])
    dest_vec = np.array([0.0, 0.0, -1.0]) if pole_type == 'south' else np.array([0.0, 0.0, 1.0])
    v = np.cross(target_vec, dest_vec)
    s = np.linalg.norm(v)
    c = np.dot(target_vec, dest_vec)
    if s < 1e-10:
        if c > 0: return np.eye(3)
        else: return np.array([[1,0,0],[0,-1,0],[0,0,-1]])
    vx = np.array([
        [0, -v[2], v[1]],
        [v[2], 0, -v[0]],
        [-v[1], v[0], 0]
    ])
    rot_matrix = np.eye(3) + vx + (vx @ vx) * ((1 - c) / (s**2))
    return rot_matrix

def rotate_to_south_pole(vertices, polygons, target_lat=None, target_lon=None, align_type='face', shape=None):
    """
    多面体の初期方位を正規化します。
    Group A (vertex align): 頂点インデックス0を南極(0,0,-1)へ。
    Group B / Truncated (face align): 面0の中心を南極(0,0,-1)へ。
    """
    if target_lat is not None and target_lon is not None:
        print(f"--- Rotating sphere to bring ({target_lat}, {target_lon}) to South Pole ---")
        return rotate_sphere_to_pole(vertices, target_lat, target_lon), polygons

    if len(polygons) == 0 or shape == 'gores':
        return vertices, polygons

    # 正規化のためのターゲット点選定
    face0 = polygons[0]
    if align_type == 'vertex':
        # Group A: 最初の頂点を南極へ
        target_pt = np.array(vertices[face0[0]])
    else:
        # Group B / Truncated: 面0の中心を南極へ
        pts = np.array([vertices[i] for i in face0])
        target_pt = np.mean(pts, axis=0)
    
    target_pt = target_pt / (np.linalg.norm(target_pt) + 1e-12)
    
    # ターゲット地点の緯度経度を計算
    # z = sin(lat) -> lat = asin(z)
    lat = np.degrees(np.arcsin(np.clip(target_pt[2], -1.0, 1.0)))
    lon = np.degrees(np.arctan2(target_pt[1], target_pt[0]))
    
    print(f"--- Normalizing {shape} orientation: {align_type} at ({lat:.2f}, {lon:.2f}) -> South Pole ---")
    return rotate_sphere_to_pole(vertices, lat, lon, pole_type='south'), polygons
