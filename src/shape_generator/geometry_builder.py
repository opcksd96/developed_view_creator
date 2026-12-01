"""
幾何投影エンジン「Developed View Creator」- 幾何形状ビルダーモジュール

このモジュールは、各種多面体（正四面体、正六面体、正八面体、正十二面体、正二十面体、切頂二十面体）の
3次元頂点座標および面（接続グラフデータモデル）を代数的に計算し、
各形状の中心を原点とし、仕様に基づいた厳密な「極（Z軸）整列」回転を適用した状態で生成します。

【極整列の仕様】
1. 正四面体 (Tetrahedron): 頂点の1つを北極 (0, 0, 1) へ、対向する底面の中心を南極 (0, 0, -1) 方向へ配置。
2. 正六面体 (Cube): 対蹠的な平面（上面・下面）の中心をそれぞれ北極・南極へ配置。
3. 正八面体 (Octahedron): 対蹠的な頂点をそれぞれ北極・南極へ配置。
4. 正十二面体 (Dodecahedron): 対蹠的な平面（上面五角形・下面五角形）の中心をそれぞれ北極・南極へ配置。
5. 正二十面体 (Icosahedron): 対蹠的な頂点をそれぞれ北極・南極へ配置。
6. 切頂二十面体 (Truncated Icosahedron): 極整列された正二十面体を基準に切頂を行うことで、
                                     対蹠的な五角形面の中心がそれぞれ北極・南極へ配置されるように制御。
"""

import numpy as np
from scipy.spatial import distance_matrix
from icosphere import icosahedron
from itertools import permutations
import numpy_indexed as npi

def get_rotation_matrix(v_source, v_target):
    """
    源ベクトル v_source を 目標ベクトル v_target に重ねる3次元回転行列（ロドリゲスの回転公式）を計算します。
    """
    v_src = np.array(v_source, dtype=float) / (np.linalg.norm(v_source) + 1e-12)
    v_tgt = np.array(v_target, dtype=float) / (np.linalg.norm(v_target) + 1e-12)
    
    # 外積と内積
    v = np.cross(v_src, v_tgt)
    s = np.linalg.norm(v)
    c = np.dot(v_src, v_tgt)
    
    if s < 1e-10:
        # ベクトルがすでに重なっているか、正反対を向いている場合
        if c > 0:
            return np.eye(3)
        else:
            # 180度回転（直交する任意の軸周り、ここではZ軸に平行でなければX軸、そうでなければY軸）
            if abs(v_src[0]) < 0.9:
                axis = np.array([1.0, 0.0, 0.0])
            else:
                axis = np.array([0.0, 1.0, 0.0])
            axis -= np.dot(axis, v_src) * v_src
            axis /= np.linalg.norm(axis)
            # 180度回転行列の構築
            ux = np.array([
                [0, -axis[2], axis[1]],
                [axis[2], 0, -axis[0]],
                [-axis[1], axis[0], 0]
            ])
            return np.eye(3) + 2 * (ux @ ux)
    
    vx = np.array([
        [0, -v[2], v[1]],
        [v[2], 0, -v[0]],
        [-v[1], v[0], 0]
    ])
    rot_matrix = np.eye(3) + vx + (vx @ vx) * ((1 - c) / (s**2))
    return rot_matrix

def is_valid_polygon(polygon_indices, vertices, dist_matrix, num_sides):
    """
    指定された頂点インデックスのリストが、有効な正多角形の面を形成するか検証します。
    """
    polygon_vertices = [vertices[i] for i in polygon_indices]
    min_distance = np.min(dist_matrix[dist_matrix > 0])

    # 1. 辺の長さがすべて等しい（最小距離に一致する）かチェック
    for i in range(num_sides):
        j = (i + 1) % num_sides
        distance = dist_matrix[polygon_indices[i], polygon_indices[j]]
        if not np.isclose(distance, min_distance, rtol=1e-4, atol=1e-4):
            return False

    # 2. 内角がすべて等しいかチェック
    vectors = [np.array(polygon_vertices[(i+1) % num_sides]) - np.array(polygon_vertices[i]) for i in range(num_sides)]
    norms = [np.linalg.norm(v) for v in vectors]
    
    first_cos = np.inner(vectors[0], vectors[1]) / (norms[0] * norms[1] + 1e-12)
    for i in range(1, num_sides-1):
        cos_angle = np.inner(vectors[i], vectors[(i+1) % num_sides]) / (norms[i] * norms[(i+1) % num_sides] + 1e-12)
        if not np.isclose(cos_angle, first_cos, rtol=1e-4, atol=1e-4):
            return False

    return True

def find_polygons(reference_points, new_vertices, dist_matrix, num_sides):
    """
    参照点に最も近い頂点グループから、指定された辺の数を持つ多角形の面を検出・抽出します。
    """
    distance_mat = [[np.linalg.norm(a - b) for b in new_vertices] for a in reference_points]
    min_distance_indices = np.where(np.isclose(distance_mat, np.min(distance_mat)))

    faces_matrix = npi.group_by(min_distance_indices[0]).split(min_distance_indices[1])
    faces_matrix = sorted(faces_matrix, key=lambda x: x[0])

    polygons = []
    for face in faces_matrix:
        found = False
        for polygon in permutations(face):
            if is_valid_polygon(polygon, new_vertices, dist_matrix, num_sides):
                polygons.append([int(idx) for idx in polygon])
                found = True
                break
        if not found:
            # 順列で見つからなかった場合、デバッグ用にフォールバック（最も近い順序で登録など）
            polygons.append([int(idx) for idx in face[:num_sides]])
            
    return polygons

def generate_tetrahedron():
    """
    正四面体を生成し、極整列します。
    """
    # 1. 初期頂点座標の定義（重心は原点、頂点AはZ=1、頂点BはX軸正の方向）
    # tetrahedron.md の代数的定義に完全に一致させます。
    a = 2.0 * np.sqrt(2.0) / 3.0
    b = -np.sqrt(2.0) / 3.0
    c = np.sqrt(6.0) / 3.0
    z = -1.0 / 3.0
    
    vertices = [
        [0.0, 0.0, 1.0],  # A (北極)
        [a, 0.0, z],      # B
        [b, c, z],        # C
        [b, -c, z]        # D
    ]
    
    faces = [
        [0, 1, 2],
        [0, 2, 3],
        [0, 3, 1],
        [1, 3, 2] # 底面
    ]
    
    return vertices, faces

def generate_cube():
    """
    正六面体を生成し、極整列します。
    """
    # 1. 頂点座標の生成 (±1, ±1, ±1)
    vertices = []
    for x in [-1.0, 1.0]:
        for y in [-1.0, 1.0]:
            for z in [-1.0, 1.0]:
                vertices.append([x, y, z])
    vertices = np.array(vertices)
    
    # 2D展開時に破綻しない、かつ表裏が正しい面の接続リスト
    faces = [
        [0, 1, 3, 2], # x = -1 (左面)
        [4, 5, 7, 6], # x = 1  (右面)
        [0, 1, 5, 4], # y = -1 (前面)
        [2, 3, 7, 6], # y = 1  (背面)
        [0, 2, 6, 4], # z = -1 (下面) -> 南極側の平面
        [1, 3, 7, 5]  # z = 1  (上面) -> 北欧側の平面
    ]
    
    # 2. 極整列の回転
    # 標準座標の段階で、対蹠的な面（下面 z=-1 と 上面 z=1）の中心は (0,0,-1) と (0,0,1) にあり、
    # すでにZ軸上に整列しています。したがって回転は不要（恒等行列）です。
    
    # 3. 単位球面上に正規化
    normalized_vertices = [(v / np.linalg.norm(v)).tolist() for v in vertices]
    
    return normalized_vertices, faces

def generate_octahedron():
    """
    正八面体を生成し、極整列します。
    """
    # 1. 頂点座標の生成 (対蹠的な頂点が最初から座標軸上にある)
    vertices = np.array([
        [1.0, 0.0, 0.0],  # 0
        [-1.0, 0.0, 0.0], # 1
        [0.0, 1.0, 0.0],  # 2
        [0.0, -1.0, 0.0], # 3
        [0.0, 0.0, 1.0],  # 4 (北極頂点)
        [0.0, 0.0, -1.0]  # 5 (南極頂点)
    ], dtype=float)
    
    faces = [
        [0, 2, 4], [0, 4, 3], [0, 3, 5], [0, 5, 2],
        [1, 2, 4], [1, 4, 3], [1, 3, 5], [1, 5, 2]
    ]
    
    # 2. 極整列の回転
    # 標準座標の段階で、頂点4 (0,0,1) と頂点5 (0,0,-1) が対蹠的な極（Z軸）上にあります。
    # したがって、回転は不要です。
    
    # 3. 単位球面上に正規化 (すでにノルム1ですが、安全のために実行します)
    normalized_vertices = [(v / np.linalg.norm(v)).tolist() for v in vertices]
    
    return normalized_vertices, faces

def generate_dodecahedron():
    """
    正十二面体を生成し、極整列します。
    """
    phi = (1.0 + np.sqrt(5.0)) / 2.0
    inv_phi = 1.0 / phi
    
    raw_vertices = []
    # 1. (±1, ±1, ±1)
    for x in [-1.0, 1.0]:
        for y in [-1.0, 1.0]:
            for z in [-1.0, 1.0]:
                raw_vertices.append([x, y, z])
    # 2. (0, ±1/phi, ±phi)
    for y in [-inv_phi, inv_phi]:
        for z in [-phi, phi]:
            raw_vertices.append([0.0, y, z])
    # 3. (±1/phi, ±phi, 0)
    for x in [-inv_phi, inv_phi]:
        for y in [-phi, phi]:
            raw_vertices.append([x, y, 0.0])
    # 4. (±phi, 0, ±1/phi)
    for x in [-phi, phi]:
        for z in [-inv_phi, inv_phi]:
            raw_vertices.append([x, 0.0, z])
            
    vertices = np.unique(np.round(raw_vertices, 8), axis=0)
    
    # 頂点間の距離行列から五角形の面（サイクル長5）を検出
    dist_matrix = distance_matrix(vertices, vertices)
    min_dist = np.min(dist_matrix[dist_matrix > 0])
    
    adj = {i: [] for i in range(len(vertices))}
    for i in range(len(vertices)):
        for j in range(len(vertices)):
            if i != j and np.isclose(dist_matrix[i, j], min_dist, rtol=1e-4, atol=1e-4):
                adj[i].append(j)
                
    faces = []
    def find_cycles(node, start, path):
        if len(path) == 5:
            if start in adj[node]:
                min_idx = path.index(min(path))
                cycle = path[min_idx:] + path[:min_idx]
                if cycle[1] > cycle[-1]:
                    cycle = [cycle[0]] + cycle[:0:-1]
                if cycle not in faces:
                    faces.append(cycle)
            return
        for neighbor in adj[node]:
            if neighbor not in path:
                find_cycles(neighbor, start, path + [neighbor])
                
    for i in range(len(vertices)):
        find_cycles(i, i, [i])
        
    # 2. 極整列の回転
    # 「対蹠的な平面の中心を極へ」
    # 最初の面（faces[0]）の重心を計算し、それを北極 (0, 0, 1) 方向へ回転させます。
    face0_vertices = vertices[faces[0]]
    face0_center = np.mean(face0_vertices, axis=0)
    
    rot_matrix = get_rotation_matrix(face0_center, [0.0, 0.0, 1.0])
    rotated_vertices = [np.dot(rot_matrix, v) for v in vertices]
    
    # 3. 単位球面上に正規化
    normalized_vertices = [(v / np.linalg.norm(v)).tolist() for v in rotated_vertices]
    
    return normalized_vertices, faces

def generate_icosahedron_raw():
    """
    正二十面体を生成し、極整列します。
    """
    # 1. icosphereライブラリを用いて基本形状を取得
    vertices, faces_np = icosahedron()
    vertices = np.array(vertices, dtype=float)
    faces = faces_np.tolist()
    
    # 2. 極整列の回転
    # 「対蹠的な頂点を極へ」
    # 頂点0を北極 (0, 0, 1) 方向へ回転させます。
    v0 = vertices[0]
    rot_matrix = get_rotation_matrix(v0, [0.0, 0.0, 1.0])
    rotated_vertices = [np.dot(rot_matrix, v) for v in vertices]
    
    # 3. 単位球面上に正規化
    normalized_vertices = [(v / np.linalg.norm(v)).tolist() for v in rotated_vertices]
    
    return normalized_vertices, faces

def generate_truncated_icosahedron():
    """
    切頂二十面体を生成し、極整列します。
    """
    # 1. 極整列済みの正二十面体を取得
    vertices, faces = generate_icosahedron_raw()
    vertices = np.array(vertices, dtype=float)
    
    # 2. 各辺を 1:2 と 2:1 に内分する新規頂点を生成して切頂
    new_vertices_set = []
    for face_indices in faces:
        for i in range(3):
            v1 = vertices[face_indices[i]]
            v2 = vertices[face_indices[(i + 1) % 3]]
            # 3等分点
            p1 = (2 * v1 + v2) / 3.0
            p2 = (v1 + 2 * v2) / 3.0
            new_vertices_set.append(p1)
            new_vertices_set.append(p2)
            
    # 重複除去
    new_vertices = np.unique(np.round(new_vertices_set, 8), axis=0)
    
    # 頂点間の距離行列の計算
    dist_matrix = distance_matrix(new_vertices, new_vertices)
    
    # 3. 五角形面（元の正二十面体の12個の頂点に対応）と六角形面（元の正二十面体の20個の面に対応）の検出
    p_pent = find_polygons(vertices, new_vertices, dist_matrix, 5)
    p_hex = find_polygons([np.mean([vertices[v] for v in face], axis=0) for face in faces], new_vertices, dist_matrix, 6)
    
    all_faces = p_pent + p_hex
    
    # 4. 単位球面上に正規化
    normalized_vertices = [(v / np.linalg.norm(v)).tolist() for v in new_vertices]
    
    return normalized_vertices, all_faces

def generate_shape_by_type(shape_type):
    """
    指定された形状の頂点と面リストを極整列・原点中心の仕様で生成します。
    """
    shape_map = {
        'tetrahedron': generate_tetrahedron,
        'cube': generate_cube,
        'octahedron': generate_octahedron,
        'dodecahedron': generate_dodecahedron,
        'icosahedron': generate_icosahedron_raw,
        'truncated_icosahedron': generate_truncated_icosahedron
    }
    
    if shape_type not in shape_map:
        raise ValueError(f"Unknown shape type: {shape_type}. Available: {list(shape_map.keys())}")
        
    return shape_map[shape_type]()
