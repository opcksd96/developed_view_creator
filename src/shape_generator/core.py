'''
このファイルには、正二十面体の頂点データと面のデータから、
切頂二十面体の頂点データと面のデータを作成する関数群が入っています。
'''
from itertools import permutations

import numpy as np
import numpy_indexed as npi
from icosphere import icosahedron
from scipy.spatial import distance_matrix

from .modifier import rotate_to_south_pole


def is_valid_polygon(polygon_indices, vertices, dist_matrix, num_sides):
    """
    与えられた頂点インデックスのリストが、指定された辺の数を持つ有効な多角形を形成するかどうかをチェックします。

    Args:
    polygon_indices (list): 多角形を構成する頂点のインデックスのリスト。
    vertices (np.ndarray): 頂点の座標リスト。各行が1つの頂点のx, y, z座標を表します。
    dist_matrix (np.ndarray): 頂点間の距離行列。dist_matrix[i, j] は頂点 i と頂点 j の間の距離を表します。
    num_sides (int): 多角形の辺の数。

    Returns:
    bool: 多角形が有効な場合True、そうでない場合False。
    """
    # 多角形の頂点座標を取得
    polygon_vertices = [vertices[i] for i in polygon_indices]

    # 最小距離を事前に計算（dist_matrixから非ゼロの最小値）
    min_distance = np.min(dist_matrix[dist_matrix > 0])

    # エッジの長さをチェック
    for i in range(num_sides):
        j = (i + 1) % num_sides  # 最後の頂点から最初の頂点へのエッジを考慮
        distance = dist_matrix[polygon_indices[i], polygon_indices[j]]
        if not np.isclose(distance, min_distance, rtol=1e-5):
            return False

    # 角度をチェック - より効率的な方法でベクトル計算
    vectors = [np.array(polygon_vertices[(i+1) % num_sides]) - np.array(polygon_vertices[i]) for i in range(num_sides)]
    norms = [np.linalg.norm(v) for v in vectors]

    # 最初の内積コサイン値を基準として使用
    first_cos = np.inner(vectors[0], vectors[1]) / (norms[0] * norms[1])

    # 残りの内積コサイン値を比較
    for i in range(1, num_sides-1):
        cos_angle = np.inner(vectors[i], vectors[(i+1) % num_sides]) / (norms[i] * norms[(i+1) % num_sides])
        if not np.isclose(cos_angle, first_cos, rtol=1e-5):
            return False

    return True


def find_polygons(reference_points, new_vertices, dist_matrix, num_sides):
    """
    指定された参照点に基づいて、多角形の面を検出します。

    Args:
    reference_points (np.ndarray): 参照点の配列。
    new_vertices (np.ndarray): 新しい頂点の配列。
    dist_matrix (np.ndarray): 距離行列。
    num_sides (int): 多角形の辺の数。

    Returns:
    list: 多角形を形成する頂点のリストのリスト。
    """
    # 各頂点間の距離を計算する。
    distance_matrix = [[np.linalg.norm(a - b) for b in new_vertices] for a in reference_points]

    # 辺の長さが最小のものを選択する。
    min_distance_indices = np.where(np.isclose(distance_matrix, np.min(distance_matrix)))

    # 最小の距離を持つ頂点ペアを取得する(つまり面を形成する辺の集合を作る)。
    faces_matrix = npi.group_by(min_distance_indices[0]).split(min_distance_indices[1]) # type: ignore

    # faces_matrix をただのリストとして扱い、最初の要素（整数）に基づいてソートする。
    faces_matrix = sorted(faces_matrix, key=lambda x: x[0])
    # print(pd.DataFrame(faces_matrix))

    # 多面体を形成する頂点をリストとして、リストのリストを作成する。
    polygons = []

    for face in faces_matrix:
        # 多角形の頂点を多角形を形成する辺の順序にソートする。
        # 可能性のある順序をすべて取得する。
        for polygon in permutations(face):

            # もしすべての辺の長さが、同じ長さなら、多角形の一辺の可能性がある。
            if is_valid_polygon(polygon, new_vertices, dist_matrix, num_sides):
                polygons.append(list(polygon))
                break

    return polygons


def generate_tetrahedron():
    v = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], dtype=float)
    f = [[0, 1, 2], [0, 2, 3], [0, 3, 1], [1, 3, 2]]
    return v.tolist(), f

def generate_cube():
    v = []
    for x in [-1, 1]:
        for y in [-1, 1]:
            for z in [-1, 1]:
                v.append([float(x), float(y), float(z)])
    f = [[0, 1, 3, 2], [4, 5, 7, 6], [0, 1, 5, 4], [2, 3, 7, 6], [0, 2, 6, 4], [1, 3, 7, 5]]
    return v, f

def generate_octahedron():
    v = [[1.0, 0, 0], [-1.0, 0, 0], [0, 1.0, 0], [0, -1.0, 0], [0, 0, 1.0], [0, 0, -1.0]]
    f = [[0, 2, 4], [0, 4, 3], [0, 3, 5], [0, 5, 2], [1, 2, 4], [1, 4, 3], [1, 3, 5], [1, 5, 2]]
    return v, f

def generate_icosahedron():
    vertices, faces = icosahedron()
    return vertices.tolist(), faces.tolist() if hasattr(faces, 'tolist') else faces

def generate_dodecahedron():
    phi = (1 + np.sqrt(5)) / 2
    inv_phi = 1 / phi
    v = []
    
    # 1. (±1, ±1, ±1)
    for x in [-1, 1]:
        for y in [-1, 1]:
            for z in [-1, 1]:
                v.append([float(x), float(y), float(z)])
                
    # 2. (0, ±1/phi, ±phi)
    for y in [-inv_phi, inv_phi]:
        for z in [-phi, phi]:
            v.append([0.0, float(y), float(z)])
            
    # 3. (±1/phi, ±phi, 0)
    for x in [-inv_phi, inv_phi]:
        for y in [-phi, phi]:
            v.append([float(x), float(y), 0.0])
            
    # 4. (±phi, 0, ±1/phi)
    for x in [-phi, phi]:
        for z in [-inv_phi, inv_phi]:
            v.append([float(x), 0.0, float(z)])
            
    v = np.unique(np.round(v, 8), axis=0).tolist()
    
    # 頂点間の距離行列から辺（最小距離）を特定
    dist_matrix = distance_matrix(v, v)
    min_dist = np.min(dist_matrix[dist_matrix > 0])
    
    # 隣接リストの作成
    adj = {i: [] for i in range(len(v))}
    for i in range(len(v)):
        for j in range(len(v)):
            if i != j and np.isclose(dist_matrix[i, j], min_dist):
                adj[i].append(j)
                
    # 長さ5のサイクル（正五角形の面）を検出
    polygons = []
    def find_cycles(node, start, path):
        if len(path) == 5:
            if start in adj[node]:
                # サイクル発見。一意な表現に正規化
                min_idx = path.index(min(path))
                cycle = path[min_idx:] + path[:min_idx]
                if cycle[1] > cycle[-1]:
                    cycle = [cycle[0]] + cycle[:0:-1] # 逆順
                if cycle not in polygons:
                    polygons.append(cycle)
            return
        for neighbor in adj[node]:
            if neighbor not in path:
                find_cycles(neighbor, start, path + [neighbor])

    for i in range(len(v)):
        find_cycles(i, i, [i])
        
    return v, polygons


def generate_shape(shape_type="truncated_icosahedron", target_lat=None, target_lon=None, num_gores=12):
    """
    指定された形状の頂点と面を生成します。
    """
    if shape_type == "truncated_icosahedron":
        vertices, faces = generate_truncated_icosahedron_raw()
    elif shape_type == "tetrahedron":
        vertices, faces = generate_tetrahedron()
    elif shape_type == "cube":
        vertices, faces = generate_cube()
    elif shape_type == "octahedron":
        vertices, faces = generate_octahedron()
    elif shape_type == "dodecahedron":
        vertices, faces = generate_dodecahedron()
    elif shape_type == "icosahedron":
        vertices, faces = icosahedron()
        vertices = vertices.tolist()
    elif shape_type == "parallelepiped":
        vertices, faces = generate_parallelepiped(2.0, 3.0, 4.0)
    elif shape_type == "gores":
        vertices, faces = generate_gores(num_gores=num_gores, lat_divs=18)
    else:
        raise ValueError(f"Unknown shape type: {shape_type}")

    # 南極回転と正規化
    align_type = 'face'
    if shape_type in ['tetrahedron', 'octahedron', 'icosahedron']:
        align_type = 'vertex'
        
    rotated_vertices, faces = rotate_to_south_pole(vertices, faces, target_lat=target_lat, target_lon=target_lon, align_type=align_type, shape=shape_type)
    normalized_vertices = [(np.array(v) / np.linalg.norm(np.array(v))).tolist() for v in rotated_vertices]
    
    return normalized_vertices, faces

def generate_parallelepiped(a, b, c):
    """
    直方体を生成する
    """
    v = []
    for x in [-a/2, a/2]:
        for y in [-b/2, b/2]:
            for z in [-c/2, c/2]:
                v.append([float(x), float(y), float(z)])
    # 頂点インデックスの定義
    # 0:(-,-,-), 1:(-,-,+), 2:(-,+,,-), 3:(-,+,+), 4:(+,-,-), 5:(+,-,+), 6:(+,+,-), 7:(+,+,+)
    f = [
        [0, 1, 3, 2], # x = -a/2
        [4, 5, 7, 6], # x = a/2
        [0, 1, 5, 4], # y = -b/2
        [2, 3, 7, 6], # y = b/2
        [0, 2, 6, 4], # z = -c/2
        [1, 3, 7, 5]  # z = c/2
    ]
    return v, f

def generate_gores(num_gores=12, lat_divs=18):
    """
    地球儀の「舟型」（gores / 舟型多円錐図法風）をシミュレートする形状を生成します。
    """
    vertices = []
    faces = []
    
    lons = np.linspace(-180, 180, num_gores + 1)
    lats = np.linspace(-90, 90, lat_divs + 1)
    
    for i in range(num_gores):
        lon_left = lons[i]
        lon_right = lons[i+1]
        
        # 舟型の輪郭（左側を下から上へ、右側を上から下へ）
        left_indices = []
        for j in range(lat_divs + 1):
            lat = lats[j]
            # 極では左右の経度の中間を使用
            phi = np.radians((lon_left + lon_right) / 2) if j == 0 or j == lat_divs else np.radians(lon_left)
            theta = np.radians(90 - lat)
            x, y, z = np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)
            left_indices.append(len(vertices))
            vertices.append([x, y, z])
            
        right_indices = []
        for j in range(lat_divs - 1, 0, -1):
            lat = lats[j]
            phi = np.radians(lon_right)
            theta = np.radians(90 - lat)
            x, y, z = np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)
            right_indices.append(len(vertices))
            vertices.append([x, y, z])
            
        faces.append(left_indices + right_indices)
                    
    return vertices, faces

def generate_truncated_icosahedron_raw():
    # 既存の generate_truncated_icosahedron の中身 (回転前まで)
    vertices, faces = icosahedron()
    new_vertices = []
    for face_indices in faces:
        for i in range(3):
            v1 = vertices[face_indices[i]]
            v2 = vertices[face_indices[(i + 1) % 3]]
            new_vertices.extend([(v1 + 2 * v2) / 3, (2 * v1 + v2) / 3])
            new_vertices = np.unique(new_vertices, axis=0).tolist()
    dist_matrix = distance_matrix(new_vertices, new_vertices)
    p_pent = find_polygons(vertices, new_vertices, dist_matrix, 5)
    p_hex = find_polygons([np.mean([vertices[v] for v in face], axis=0) for face in faces], new_vertices, dist_matrix, 6)
    return new_vertices, p_pent + p_hex

def generate_truncated_icosahedron():
    # 互換性のためのラッパー
    return generate_shape("truncated_icosahedron")
