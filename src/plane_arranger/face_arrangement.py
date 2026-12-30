import random

import numpy as np


def calculate_y_limits_generalized(face_radius, count_y=5):
    """
    多面体の半径に基づいて、動的に Y 制限を計算します。
    """
    y_min = -face_radius * count_y
    y_max = face_radius * count_y
    return y_min, y_max

def arrange_faces_generalized(graph, method='random_walk', max_iterations=2000, y_limits=None, papercraft=False, inner_radii=None):
    """
    手順0〜6に従い、確定的なフローで展開図を構築します。
    """
    development_data = {}
    visited_faces = set()
    explored_edges = {f: set() for f in range(graph.face_count)}
    entry_edge_map = {}

    # --- 手順0: 面0を原点に配置 ---
    base_face = 0
    v_indices = graph.faces[base_face]
    pts_3d = [graph.vertices[v] for v in v_indices]
    center_3d = np.mean(pts_3d, axis=0)
    
    # 手順1: X軸平行辺(Edge 0)の設定
    p0_3d = pts_3d[0]
    p1_3d = pts_3d[1]
    u_3d = (p1_3d - p0_3d) / (np.linalg.norm(p1_3d - p0_3d) + 1e-10)
    v_3d_approx = center_3d - p0_3d
    v_3d = v_3d_approx - np.dot(v_3d_approx, u_3d) * u_3d
    v_3d = v_3d / (np.linalg.norm(v_3d) + 1e-10)
    if np.dot(np.cross(u_3d, v_3d), center_3d) < 0:
        u_3d = -u_3d

    initial_coords = []
    for v_idx, V in zip(v_indices, pts_3d):
        diff = V - center_3d
        initial_coords.append([int(v_idx), np.dot(diff, u_3d), np.dot(diff, v_3d)])
        
    development_data[base_face] = {'center': [0.0, 0.0], 'coordinates': initial_coords, 'type': 'poly-face'}
    visited_faces.add(base_face)

    is_soccer_ball_type = any(len(graph.faces[f]) == 6 for f in range(graph.face_count))
    if papercraft and is_soccer_ball_type:
        # 拘束条件の再定義
        i5 = inner_radii.get(5, 0.3) if inner_radii else 0.3
        i6 = inner_radii.get(6, 0.35) if inner_radii else 0.35
        # 先輩の新しい方程式（上下大幅緩和版 -> 限界テスト）
        y_min_limit = -(i6 * 6 + i5)
        y_max_limit = -i6
        
        # 手順1の続き: X軸平行辺に繋がる6角形を確定配置
        v1_idx, v2_idx = v_indices[0], v_indices[1]
        first_nb = next((f for f in graph.edge_to_faces[tuple(sorted((int(v1_idx), int(v2_idx))))] if f != base_face))
        
        success, nfd = _calculate_neighbor_placement(development_data[base_face], graph.faces[first_nb], v1_idx, v2_idx, None, graph)
        if success:
            development_data[first_nb] = nfd
            visited_faces.add(first_nb)
            explored_edges[base_face].add(0)
            neighbor_v = graph.faces[first_nb]
            for j in range(len(neighbor_v)):
                if (neighbor_v[j] == v2_idx and neighbor_v[(j+1)%len(neighbor_v)] == v1_idx):
                    entry_edge_map[first_nb] = j
                    break

        # 手順2〜4: 6角形だけを一直線に配置
        hex_indices = [f for f in range(graph.face_count) if len(graph.faces[f]) == 6]
        for _retry_spine in range(100):
            if all(f in visited_faces for f in hex_indices): break
            # リセット：面0だけを残して白紙に戻す
            visited_faces = {base_face}
            development_data = {base_face: development_data[base_face]}
            for f in range(graph.face_count): explored_edges[f].clear()
            entry_edge_map.clear()
            
            # 手順1の再実行: 最初の6角形を配置
            v1_idx, v2_idx = v_indices[0], v_indices[1]
            first_nb = next((f for f in graph.edge_to_faces[tuple(sorted((int(v1_idx), int(v2_idx))))] if f != base_face))
            success, nfd = _calculate_neighbor_placement(development_data[base_face], graph.faces[first_nb], v1_idx, v2_idx, None, graph)
            if success:
                development_data[first_nb] = nfd
                visited_faces.add(first_nb)
                explored_edges[base_face].add(0)
                for j in range(6):
                    if graph.faces[first_nb][j] == v2_idx and graph.faces[first_nb][(j+1)%6] == v1_idx:
                        entry_edge_map[first_nb] = j
                        break
            
            stack = [f for f in list(visited_faces) if len(graph.faces[f]) == 6]
            while stack and not all(f in visited_faces for f in hex_indices):
                curr = stack[-1]
                v_ind = graph.faces[curr]
                entry_idx = entry_edge_map.get(curr, -1)
                order = list(range(6))
                if entry_idx != -1:
                    # 6角形の隣人は entry_idx ± 2 にある (±3は5角形)
                    targets = [(entry_idx + 2) % 6, (entry_idx + 4) % 6]
                    for t in targets:
                        if t in order: order.remove(t)
                    random.shuffle(targets)
                    random.shuffle(order)
                    order = targets + order
                else:
                    random.shuffle(order)
                
                found = False
                for i in order:
                    if i in explored_edges[curr]: continue
                    v1, v2 = v_ind[i], v_ind[(i+1)%6]
                    nb = next((f for f in graph.edge_to_faces[tuple(sorted((int(v1), int(v2))))] if f != curr), None)
                    if nb is not None and nb not in visited_faces and len(graph.faces[nb]) == 6:
                        success, nf = _calculate_neighbor_placement(development_data[curr], graph.faces[nb], v1, v2, None, graph)
                        if success and not _check_overlap(nf, development_data):
                            # 先輩の極限象限制限 (x >= 0, y_min_limit <= y <= y_max_limit)
                            # 演算誤差を考慮し、0.01 の遊びを持たせる
                            nc = nf['center']
                            if nc[0] >= -0.01 and y_min_limit - 0.01 <= nc[1] <= y_max_limit + 0.01:
                                development_data[nb] = nf
                                visited_faces.add(nb)
                                explored_edges[curr].add(i)
                                for j in range(6):
                                    if graph.faces[nb][j] == v2 and graph.faces[nb][(j+1)%6] == v1:
                                        entry_edge_map[nb] = j
                                        break
                                stack.append(nb)
                                found = True
                                break
                    explored_edges[curr].add(i)
                if not found: stack.pop()
            if all(f in visited_faces for f in hex_indices): break
            for f in hex_indices: explored_edges[f].clear()

        # 手順5: 残りの5角形を隙間に配置
        pent_indices = [f for f in range(graph.face_count) if len(graph.faces[f]) == 5 and f != base_face]
        for f_idx in [f for f in list(visited_faces) if len(graph.faces[f]) == 6]:
            v_ind = graph.faces[f_idx]
            for i in range(len(v_ind)):
                v1, v2 = v_ind[i], v_ind[(i+1)%len(v_ind)]
                nb = next((f for f in graph.edge_to_faces[tuple(sorted((int(v1), int(v2))))] if f != f_idx), None)
                if nb is not None and nb in pent_indices and nb not in visited_faces:
                    success, nf = _calculate_neighbor_placement(development_data[f_idx], graph.faces[nb], v1, v2, None, graph)
                    if success and not _check_overlap(nf, development_data):
                        # 5角形は、x軸と平行な辺（y座標が同じ）にのみ接続を許可する
                        coords_2d = {int(c[0]): np.array(c[1:]) for c in development_data[f_idx]['coordinates']}
                        if abs(coords_2d[int(v1)][1] - coords_2d[int(v2)][1]) > 1e-4:
                            continue
                            
                        # 5角形も象限制限を尊重（フラップなので遊びを許容。ただし天井 y_max_limit は厳格に）
                        nc = nf['center']
                        if nc[0] >= -0.01 and y_min_limit - (i6 * 1.5) <= nc[1] <= y_max_limit + 0.01:
                            development_data[nb] = nf
                            visited_faces.add(nb)

        # 手順6: 配置漏れ最終チェック
        if len(visited_faces) < graph.face_count:
            for _f_idx in list(visited_faces):
                v_ind = graph.faces[_f_idx]
                for i in range(len(v_ind)):
                    v1, v2 = v_ind[i], v_ind[(i+1)%len(v_ind)]
                    nb = next((f for f in graph.edge_to_faces[tuple(sorted((int(v1), int(v2))))] if f != _f_idx), None)
                    if nb is not None and nb not in visited_faces:
                        success, nf = _calculate_neighbor_placement(development_data[_f_idx], graph.faces[nb], v1, v2, None, graph)
                        if success and not _check_overlap(nf, development_data):
                            development_data[nb] = nf
                            visited_faces.add(nb)
        
        return development_data

    # --- 通常の探索 (papercraft=False) ---
    initial_base_data = development_data[base_face].copy()
    best_development = development_data.copy()
    max_placed = len(visited_faces)

    for trial in range(max_iterations // 100 + 1):
        # 内部状態のリセット (初回以外)
        if trial > 0:
            visited_faces = {base_face}
            development_data = {base_face: initial_base_data}
            explored_edges = {f: set() for f in range(graph.face_count)}

        # 境界にある面（未訪問の隣接面を持つ面）のリスト
        boundary_faces = [base_face]
        
        while boundary_faces and len(visited_faces) < graph.face_count:
            # 境界からランダムに面を選択
            current_base = random.choice(boundary_faces)
            v_indices = graph.faces[current_base]
            n = len(v_indices)
            
            # まだ試していないエッジをランダムに試す
            edge_indices = [i for i in range(n) if i not in explored_edges[current_base]]
            if not edge_indices:
                boundary_faces.remove(current_base)
                continue
                
            random.shuffle(edge_indices)
            found_any_neighbor = False
            
            for i in edge_indices:
                explored_edges[current_base].add(i)
                v1_idx, v2_idx = v_indices[i], v_indices[(i + 1) % n]
                edge = tuple(sorted((int(v1_idx), int(v2_idx))))
                
                neighbor = next((f for f in graph.edge_to_faces.get(edge, []) if f != current_base), None)
                
                if neighbor is None or neighbor in visited_faces:
                    continue
                
                # 配置試行
                success, new_face_data = _calculate_neighbor_placement(
                    development_data[current_base],
                    graph.faces[neighbor],
                    v1_idx, v2_idx,
                    y_limits,
                    graph
                )
                
                if success:
                    if not _check_overlap(new_face_data, development_data):
                        development_data[neighbor] = new_face_data
                        visited_faces.add(neighbor)
                        boundary_faces.append(neighbor)
                        found_any_neighbor = True
                        break # この面からの1ステップ成功
            
            if not found_any_neighbor:
                # この面から試せるエッジがもうない場合、境界から外す
                if all(i in explored_edges[current_base] for i in range(n)):
                    if current_base in boundary_faces:
                        boundary_faces.remove(current_base)

        # 暫定ベストの更新
        if len(visited_faces) > max_placed:
            max_placed = len(visited_faces)
            best_development = development_data.copy()
            
        if max_placed == graph.face_count:
            break
            
    print(f"--- Unfolding Complete: {max_placed}/{graph.face_count} faces placed ---")
    return best_development

def _calculate_neighbor_placement(base_data, neighbor_v_indices, v1_idx, v2_idx, y_limits, graph):
    """
    共有辺を軸に、隣接する面の3D形状を2D平面に等長変換（パタンと倒す）して配置します。
    """
    coords_2d = {int(c[0]): np.array(c[1:]) for c in base_data['coordinates']}
    p1_2d = coords_2d[int(v1_idx)]
    p2_2d = coords_2d[int(v2_idx)]
    center_base_2d = np.array(base_data['center'])
    
    # 2Dでの共有辺のベクトル
    edge_vec_2d = p2_2d - p1_2d
    edge_len_2d = np.linalg.norm(edge_vec_2d)
    if edge_len_2d == 0: return False, None
    
    u_2d = edge_vec_2d / edge_len_2d
    # baseの外側に向く法線ベクトル v_2d
    v_2d = np.array([-u_2d[1], u_2d[0]])
    mid_2d = (p1_2d + p2_2d) / 2
    if np.dot(v_2d, mid_2d - center_base_2d) < 0:
        v_2d = -v_2d
        
    # 3Dでの共有辺
    p1_3d = graph.vertices[int(v1_idx)]
    p2_3d = graph.vertices[int(v2_idx)]
    edge_vec_3d = p2_3d - p1_3d
    edge_len_3d = np.linalg.norm(edge_vec_3d)
    
    if edge_len_3d == 0: return False, None
    u_3d = edge_vec_3d / edge_len_3d
    
    # neighbor面の中心
    pts_3d = [graph.vertices[int(v)] for v in neighbor_v_indices]
    center_3d = np.mean(pts_3d, axis=0)
    
    # 3Dでの面内・共有辺垂直方向のベクトル v_3d
    mid_3d = (p1_3d + p2_3d) / 2
    v_3d_approx = center_3d - mid_3d
    v_3d = v_3d_approx - np.dot(v_3d_approx, u_3d) * u_3d
    norm_v_3d = np.linalg.norm(v_3d)
    
    if norm_v_3d > 1e-8:
        v_3d = v_3d / norm_v_3d
    else:
        for pt in pts_3d:
            vec = pt - mid_3d
            vec_perp = vec - np.dot(vec, u_3d) * u_3d
            if np.linalg.norm(vec_perp) > 1e-8:
                v_3d = vec_perp / np.linalg.norm(vec_perp)
                break
                
    # 3Dから2Dへのマッピング
    new_coords = []
    for v_idx_neighbor in neighbor_v_indices:
        V = graph.vertices[int(v_idx_neighbor)]
        diff = V - mid_3d
        x = np.dot(diff, u_3d)
        y = np.dot(diff, v_3d)
        # y方向は、2Dでは base の外側に向かう v_2d に対応する
        P_2d = mid_2d + x * u_2d + y * v_2d
        new_coords.append([int(v_idx_neighbor), P_2d[0], P_2d[1]])
        
    new_center = mid_2d + np.dot(center_3d - mid_3d, u_3d) * u_2d + np.dot(center_3d - mid_3d, v_3d) * v_2d
    
    # Y制限チェック
    if y_limits:
        if new_center[1] < y_limits[0] or new_center[1] > y_limits[1]:
            return False, None
            
    return True, {
        'center': new_center.tolist(),
        'coordinates': new_coords,
        'type': 'poly-face'
    }

def _polygons_intersect(coords1, coords2, tolerance=1e-4):
    n1 = len(coords1)
    n2 = len(coords2)
    
    shared_vertices = 0
    for i in range(n1):
        for j in range(n2):
            if np.linalg.norm(coords1[i] - coords2[j]) < tolerance:
                shared_vertices += 1

    if shared_vertices >= 2:
        return False
        
    def orientation(p, q, r):
        val = (q[1] - p[1]) * (r[0] - q[0]) - (q[0] - p[0]) * (r[1] - q[1])
        if abs(val) < 1e-8: return 0
        return 1 if val > 0 else 2
        
    def on_segment(p, q, r):
        return (min(p[0], r[0]) - tolerance <= q[0] <= max(p[0], r[0]) + tolerance and 
                min(p[1], r[1]) - tolerance <= q[1] <= max(p[1], r[1]) + tolerance)

    def do_intersect(p1, q1, p2, q2):
        o1 = orientation(p1, q1, p2)
        o2 = orientation(p1, q1, q2)
        o3 = orientation(p2, q2, p1)
        o4 = orientation(p2, q2, q1)

        if o1 != o2 and o3 != o4: return True
        if o1 == 0 and on_segment(p1, p2, q1): return True
        if o2 == 0 and on_segment(p1, q2, q1): return True
        if o3 == 0 and on_segment(p2, p1, q2): return True
        if o4 == 0 and on_segment(p2, q1, q2): return True
        return False

    for i in range(n1):
        p1 = coords1[i]
        q1 = coords1[(i+1)%n1]
        for j in range(n2):
            p2 = coords2[j]
            q2 = coords2[(j+1)%n2]
            
            if (np.linalg.norm(p1 - p2) < tolerance or 
                np.linalg.norm(p1 - q2) < tolerance or 
                np.linalg.norm(q1 - p2) < tolerance or 
                np.linalg.norm(q1 - q2) < tolerance):
                continue
                
            if do_intersect(p1, q1, p2, q2):
                return True
                
    c1 = np.mean(coords1, axis=0)
    c2 = np.mean(coords2, axis=0)
    if np.linalg.norm(c1 - c2) < tolerance:
        return True
        
    return False

def _check_overlap(new_face, development_data):
    """
    正確な線分交差判定を用いて、面同士の重なりをチェックします。
    わずかに（0.995倍）縮小して判定することで、数値誤差による重なりを許容します。
    """
    coords1_raw = np.array([c[1:] for c in new_face['coordinates']])
    center1 = np.mean(coords1_raw, axis=0)
    # 1.0% 縮小
    coords1 = center1 + (coords1_raw - center1) * 0.99

    for f_idx, f_data in development_data.items():
        coords2_raw = np.array([c[1:] for c in f_data['coordinates']])
        center2 = np.mean(coords2_raw, axis=0)
        coords2 = center2 + (coords2_raw - center2) * 0.99

        if _polygons_intersect(coords1, coords2):
            return True
    return False
