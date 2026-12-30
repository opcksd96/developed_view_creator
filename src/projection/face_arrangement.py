"""
2D展開図レイアウト構築モジュール
src_org/plane_arranger/face_arrangement.py から移植・整理
"""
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
    接続グラフ (ConnectionGraph) をもとに展開図を構築します。
    papercraft=True の場合、切頂二十面体向けの確定的なフローで展開図を構築します。
    """
    development_data = {}
    visited_faces = set()
    explored_edges = {f: set() for f in range(graph.face_count)}
    entry_edge_map = {}

    # --- 南極点（Z座標が最小）を含む面を原点に配置 ---
    min_z = float('inf')
    base_face = 0
    for i, face_v_indices in graph.faces.items():
        center_z = np.mean([graph.vertices[v][2] for v in face_v_indices])
        if center_z < min_z:
            min_z = center_z
            base_face = i
    v_indices = graph.faces[base_face]
    pts_3d = [graph.vertices[v] for v in v_indices]
    center_3d = np.mean(pts_3d, axis=0)

    p0_3d = pts_3d[0]
    p1_3d = pts_3d[1]
    u_3d = (p1_3d - p0_3d) / (np.linalg.norm(p1_3d - p0_3d) + 1e-10)
    v_3d_approx = center_3d - p0_3d
    v_3d = v_3d_approx - np.dot(v_3d_approx, u_3d) * u_3d
    v_3d = v_3d / (np.linalg.norm(v_3d) + 1e-10)
    # 展開図の 2D 座標系 (+X, +Y) が必ず球体の外表面 (右手系: u x v が外向き法線と同方向)
    # になるよう正規化する。頂点リストが時計回り (CW) の形状 (切頂二十面体・正十二面体等)
    # で地図が左右反転（鏡像）になるのを防ぐ。
    if np.dot(np.cross(u_3d, v_3d), center_3d) < 0:
        u_3d = -u_3d

    initial_coords = []
    for v_idx, V in zip(v_indices, pts_3d):
        diff = V - center_3d
        initial_coords.append([int(v_idx), np.dot(diff, u_3d), np.dot(diff, v_3d)])

    development_data[base_face] = {
        'center': [0.0, 0.0],
        'coordinates': initial_coords,
        'type': 'poly-face'
    }
    visited_faces.add(base_face)

    face_sizes = {len(v) for v in graph.faces.values()}
    is_truncated_icosahedron_like = (5 in face_sizes and 6 in face_sizes)

    # --- 基本形 (canonical) モード ---
    # 教科書的なペパクラ基本形を決定的に一発で出力する。
    # 切頂二十面体については既存の決定的ペパクラフローがその基本形に当たるため、
    # canonical 指定時は papercraft フラグに関わらずそちらへ委譲する。
    if method == 'canonical':
        if is_truncated_icosahedron_like:
            papercraft = True
        else:
            canonical_data = _arrange_canonical(graph, base_face, development_data[base_face])
            if canonical_data is not None:
                print(f"--- Canonical Unfolding Complete: {len(canonical_data)}/{graph.face_count} faces placed ---")
                return canonical_data
            print("[Canonical] Recipe failed; falling back to standard search.")

    if papercraft and is_truncated_icosahedron_like:
        # 拘束条件の再定義
        i5 = inner_radii.get(5, 0.3) if inner_radii else 0.3
        i6 = inner_radii.get(6, 0.35) if inner_radii else 0.35
        y_min_limit = -(i6 * 6 + i5)
        y_max_limit = -i6
        
        # 手順1: X軸平行辺に繋がる6角形を確定配置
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
            # リセット
            visited_faces = {base_face}
            development_data = {base_face: development_data[base_face]}
            for f in range(graph.face_count): explored_edges[f].clear()
            entry_edge_map.clear()
            
            # 手順1の再実行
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
                        coords_2d = {int(c[0]): np.array(c[1:]) for c in development_data[f_idx]['coordinates']}
                        if abs(coords_2d[int(v1)][1] - coords_2d[int(v2)][1]) > 1e-4:
                            continue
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

        # 南北の向きの正規化: このペパクラフローは切頂二十面体の基本形に当たるため、
        # 他の基本形（正二十面体・正八面体）と同様に「北が上」に揃える
        _normalize_north_up(graph, development_data)
        return development_data

    # --- 通常の探索 (全多面体対応 / papercraft時はコンパクトな配置を優先選択) ---
    initial_base_data = development_data[base_face].copy()
    best_development = development_data.copy()
    max_placed = len(visited_faces)
    best_bbox_area = float('inf')

    def _bbox_area(dev_data):
        xs = [c[1] for d in dev_data.values() for c in d['coordinates']]
        ys = [c[2] for d in dev_data.values() for c in d['coordinates']]
        return (max(xs) - min(xs)) * (max(ys) - min(ys)) if xs and ys else float('inf')

    # papercraft=True なら全顔配置できた候補の中から最も印刷しやすいコンパクトな配置を選ぶ
    target_complete_samples = 15 if papercraft else 1
    complete_samples = 0
    total_trials = max(max_iterations // 100 + 1, target_complete_samples * 3)

    for trial in range(total_trials):
        if trial > 0:
            visited_faces = {base_face}
            development_data = {base_face: initial_base_data}
            explored_edges = {f: set() for f in range(graph.face_count)}

        boundary_faces = [base_face]
        use_bfs = (method == 'bfs' and trial == 0)

        while boundary_faces and len(visited_faces) < graph.face_count:
            current_base = boundary_faces[0] if use_bfs else random.choice(boundary_faces)
            v_indices_cur = graph.faces[current_base]
            n = len(v_indices_cur)

            edge_indices = [i for i in range(n) if i not in explored_edges[current_base]]
            if not edge_indices:
                boundary_faces.remove(current_base)
                continue

            if not use_bfs:
                random.shuffle(edge_indices)
            found_any_neighbor = False

            for i in edge_indices:
                explored_edges[current_base].add(i)
                v1_idx, v2_idx = v_indices_cur[i], v_indices_cur[(i + 1) % n]
                edge = tuple(sorted((int(v1_idx), int(v2_idx))))

                neighbor = next(
                    (f for f in graph.edge_to_faces.get(edge, []) if f != current_base),
                    None
                )

                if neighbor is None or neighbor in visited_faces:
                    continue

                success, new_face_data = _calculate_neighbor_placement(
                    development_data[current_base],
                    graph.faces[neighbor],
                    v1_idx, v2_idx,
                    y_limits,
                    graph
                )

                if success and not _check_overlap(new_face_data, development_data):
                    development_data[neighbor] = new_face_data
                    visited_faces.add(neighbor)
                    boundary_faces.append(neighbor)
                    found_any_neighbor = True
                    break

            if not found_any_neighbor:
                if all(i in explored_edges[current_base] for i in range(n)):
                    if current_base in boundary_faces:
                        boundary_faces.remove(current_base)

        placed_cnt = len(visited_faces)
        if placed_cnt > max_placed:
            max_placed = placed_cnt
            best_development = development_data.copy()
            best_bbox_area = _bbox_area(best_development)
        elif placed_cnt == max_placed and placed_cnt == graph.face_count:
            area = _bbox_area(development_data)
            if area < best_bbox_area:
                best_bbox_area = area
                best_development = development_data.copy()

        if placed_cnt == graph.face_count:
            complete_samples += 1
            if complete_samples >= target_complete_samples:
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

    edge_vec_2d = p2_2d - p1_2d
    edge_len_2d = np.linalg.norm(edge_vec_2d)
    if edge_len_2d == 0:
        return False, None

    u_2d = edge_vec_2d / edge_len_2d
    v_2d = np.array([-u_2d[1], u_2d[0]])
    mid_2d = (p1_2d + p2_2d) / 2
    if np.dot(v_2d, mid_2d - center_base_2d) < 0:
        v_2d = -v_2d

    p1_3d = graph.vertices[int(v1_idx)]
    p2_3d = graph.vertices[int(v2_idx)]
    edge_vec_3d = p2_3d - p1_3d
    edge_len_3d = np.linalg.norm(edge_vec_3d)
    if edge_len_3d == 0:
        return False, None
    u_3d = edge_vec_3d / edge_len_3d

    pts_3d = [graph.vertices[int(v)] for v in neighbor_v_indices]
    center_3d = np.mean(pts_3d, axis=0)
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

    new_coords = []
    for v_idx_neighbor in neighbor_v_indices:
        V = graph.vertices[int(v_idx_neighbor)]
        diff = V - mid_3d
        x = np.dot(diff, u_3d)
        y = np.dot(diff, v_3d)
        P_2d = mid_2d + x * u_2d + y * v_2d
        new_coords.append([int(v_idx_neighbor), P_2d[0], P_2d[1]])

    new_center = (
        mid_2d
        + np.dot(center_3d - mid_3d, u_3d) * u_2d
        + np.dot(center_3d - mid_3d, v_3d) * v_2d
    )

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
        if abs(val) < 1e-8:
            return 0
        return 1 if val > 0 else 2

    def on_segment(p, q, r):
        return (
            min(p[0], r[0]) - tolerance <= q[0] <= max(p[0], r[0]) + tolerance
            and min(p[1], r[1]) - tolerance <= q[1] <= max(p[1], r[1]) + tolerance
        )

    def do_intersect(p1, q1, p2, q2):
        o1 = orientation(p1, q1, p2)
        o2 = orientation(p1, q1, q2)
        o3 = orientation(p2, q2, p1)
        o4 = orientation(p2, q2, q1)
        if o1 != o2 and o3 != o4:
            return True
        if o1 == 0 and on_segment(p1, p2, q1):
            return True
        if o2 == 0 and on_segment(p1, q2, q1):
            return True
        if o3 == 0 and on_segment(p2, p1, q2):
            return True
        if o4 == 0 and on_segment(p2, q1, q2):
            return True
        return False

    for i in range(n1):
        p1 = coords1[i]
        q1 = coords1[(i + 1) % n1]
        for j in range(n2):
            p2 = coords2[j]
            q2 = coords2[(j + 1) % n2]
            if (
                np.linalg.norm(p1 - p2) < tolerance
                or np.linalg.norm(p1 - q2) < tolerance
                or np.linalg.norm(q1 - p2) < tolerance
                or np.linalg.norm(q1 - q2) < tolerance
            ):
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
    新規配置面が既存の面と重なっていないかを判定します。
    """
    coords1_raw = np.array([c[1:] for c in new_face['coordinates']])
    center1 = np.mean(coords1_raw, axis=0)
    coords1 = center1 + (coords1_raw - center1) * 0.99

    for f_data in development_data.values():
        coords2_raw = np.array([c[1:] for c in f_data['coordinates']])
        center2 = np.mean(coords2_raw, axis=0)
        coords2 = center2 + (coords2_raw - center2) * 0.99
        if _polygons_intersect(coords1, coords2):
            return True
    return False


# ============================================================
# 基本形 (canonical) 展開図
#
# 展開図の「正解」は、双対グラフ（面隣接グラフ）の全域木の選び方である。
# ここでは形状ごとに教科書的な基本形に対応する全域木を、
# 「入口辺からの相対オフセット」という再現可能なレシピで記述し、
# 既存の配置プリミティブ (_calculate_neighbor_placement / _check_overlap)
# の上で決定的に構築する。全レシピ共通の安全装置として、
# 全面配置 + 重なりなしを満たさない場合は None を返し、
# 呼び出し側は従来の探索へフォールバックする。
# ============================================================

class _CanonicalNetBuilder:
    """レシピに従って面を1枚ずつ決定的に配置するビルダー。"""

    def __init__(self, graph, root_face, root_data):
        self.graph = graph
        self.dev = {root_face: root_data}
        self.entry = {}  # face -> その面の頂点リストにおける入口辺のインデックス
        self.root = root_face

    def neighbor_across(self, face, edge_idx):
        fv = self.graph.faces[face]
        n = len(fv)
        v1, v2 = fv[edge_idx % n], fv[(edge_idx + 1) % n]
        edge = tuple(sorted((int(v1), int(v2))))
        for f in self.graph.edge_to_faces.get(edge, []):
            if f != face:
                return f, int(v1), int(v2)
        return None, int(v1), int(v2)

    def attach(self, base, edge_idx):
        """base の edge_idx 番の辺の先の隣接面を配置する。配置した面IDか None を返す。"""
        nb, v1, v2 = self.neighbor_across(base, edge_idx)
        if nb is None or nb in self.dev:
            return None
        success, data = _calculate_neighbor_placement(
            self.dev[base], self.graph.faces[nb], v1, v2, None, self.graph
        )
        if not success or _check_overlap(data, self.dev):
            return None
        self.dev[nb] = data
        # 入口辺: 隣接面の頂点リストで共有辺に一致する辺の位置
        # (形状JSONによって頂点の巻き方向が異なるため、順序なしで照合する)
        nfv = self.graph.faces[nb]
        m = len(nfv)
        for j in range(m):
            if {int(nfv[j]), int(nfv[(j + 1) % m])} == {int(v1), int(v2)}:
                self.entry[nb] = j
                break
        return nb

    def attach_rel(self, base, offset):
        """base の入口辺から offset 個先の辺の先の面を配置する。"""
        if base not in self.entry:
            return None
        n = len(self.graph.faces[base])
        return self.attach(base, (self.entry[base] + offset) % n)

    def attach_all_edges(self, base):
        placed = []
        for i in range(len(self.graph.faces[base])):
            r = self.attach(base, i)
            if r is not None:
                placed.append(r)
        return placed

    def greedy_attach_remaining(self):
        """未配置の面を、配置済みの面の空き辺から順に取り付ける (決定的)。"""
        progressed = True
        while len(self.dev) < self.graph.face_count and progressed:
            progressed = False
            for face in list(self.dev.keys()):
                for i in range(len(self.graph.faces[face])):
                    nb, _, _ = self.neighbor_across(face, i)
                    if nb is not None and nb not in self.dev:
                        if self.attach(face, i) is not None:
                            progressed = True
        return len(self.dev) == self.graph.face_count


def _canonical_star(builder, root):
    """正四面体: 中心の1面から全ての辺へ (大きな三角形の内側に逆向きの1面)。"""
    builder.attach_all_edges(root)


def _canonical_cross(builder, root):
    """正六面体 / 直方体: 中心から4辺へ十字に広げ、6面目は腕の入口反対側へ (1-4-1型)。"""
    arms = builder.attach_all_edges(root)
    if arms:
        builder.attach_rel(arms[0], 2)


def _canonical_octahedron(builder, root):
    """正八面体: ジグザグの帯6面 + 残り2面を帯の空き辺へ。

    残りの面は帯の面から順に取り付ける。root から直接取り付けると、
    帯で延長されなかった面が root の周りに固まって基本形から外れるため。
    """
    band = [root]
    cur = builder.attach(root, 1)
    if cur is not None:
        band.append(cur)
    steps = 0
    while cur is not None and steps < 4:
        cur = builder.attach_rel(cur, 2)
        if cur is not None:
            band.append(cur)
        steps += 1
    for bf in band:
        builder.attach_all_edges(bf)
    builder.greedy_attach_remaining()


def _canonical_dodecahedron(builder, root):
    """正十二面体: 中心+周囲5面の「花」を2つ作り、橋渡しの1辺でつなぐ。"""
    ring1 = builder.attach_all_edges(root)
    if not ring1:
        return
    bridge_from = ring1[0]
    ring2_first = None
    for i in range(len(builder.graph.faces[bridge_from])):
        r = builder.attach(bridge_from, i)
        if r is not None:
            ring2_first = r
            break
    if ring2_first is None:
        return
    root_neighbors = {
        builder.neighbor_across(root, k)[0]
        for k in range(len(builder.graph.faces[root]))
    }
    opposite = None
    for i in range(len(builder.graph.faces[ring2_first])):
        nb, _, _ = builder.neighbor_across(ring2_first, i)
        if nb is not None and nb not in builder.dev and nb not in root_neighbors:
            if builder.attach(ring2_first, i) is not None:
                opposite = nb
                break
    if opposite is not None:
        builder.attach_all_edges(opposite)
    builder.greedy_attach_remaining()


def _canonical_icosahedron(builder, root):
    """正二十面体: 赤道の帯10面を一周順に並べ、上下のキャップ5+5面を帯へ付ける。"""
    graph = builder.graph
    zs = graph.vertices[:, 2]
    v_top = int(np.argmax(zs))
    v_bot = int(np.argmin(zs))
    top_faces, bottom_faces, band_faces = [], [], []
    for f, fv in graph.faces.items():
        if v_top in fv:
            top_faces.append(f)
        elif v_bot in fv:
            bottom_faces.append(f)
        else:
            band_faces.append(f)
    if len(band_faces) != 10:
        return
    band_set = set(band_faces)

    # 帯の中での隣接関係だけを使って一周の順序を求める
    def band_neighbors(face):
        out = []
        for i in range(len(graph.faces[face])):
            nb, _, _ = builder.neighbor_across(face, i)
            if nb in band_set:
                out.append(nb)
        return out

    order = [band_faces[0]]
    prev, cur = None, band_faces[0]
    while len(order) < len(band_faces):
        nbs = [f for f in band_neighbors(cur) if f != prev]
        if not nbs:
            return
        nxt = nbs[0]
        order.append(nxt)
        prev, cur = cur, nxt

    # root (南極側の面) の帯隣接面から帯を並べ始める
    b0 = None
    for i in range(len(graph.faces[root])):
        nb, _, _ = builder.neighbor_across(root, i)
        if nb in band_set:
            b0 = nb
            break
    if b0 is None:
        return
    k = order.index(b0)
    order = order[k:] + order[:k]

    prev = root
    for bf in order:
        placed = None
        for i in range(len(graph.faces[prev])):
            nb, _, _ = builder.neighbor_across(prev, i)
            if nb == bf:
                placed = builder.attach(prev, i)
                break
        if placed is None:
            return
        prev = bf
    # キャップ (上下ファンの面) は帯の面からのみ取り付ける。
    # root から直接取り付けると、帯で延長されなかった2面が root の周りに
    # ファン状に固まってしまい、帯の片側に均等に並ぶ基本形にならない。
    # 各キャップは帯の面のうちちょうど1つと隣接するので、これで一意に決まる。
    for bf in order:
        builder.attach_all_edges(bf)
    builder.greedy_attach_remaining()


def _normalize_north_up(graph, dev):
    """北極を含む面群の重心が南極を含む面群より下にある場合、展開図全体を180度回転する。"""
    zs = graph.vertices[:, 2]
    v_top = int(np.argmax(zs))
    v_bot = int(np.argmin(zs))
    north = [dev[f]["center"] for f, fv in graph.faces.items() if v_top in fv and f in dev]
    south = [dev[f]["center"] for f, fv in graph.faces.items() if v_bot in fv and f in dev]
    if not north or not south:
        return
    if np.mean([c[1] for c in north]) >= np.mean([c[1] for c in south]):
        return
    for data in dev.values():
        data["center"] = [-data["center"][0], -data["center"][1]]
        data["coordinates"] = [[c[0], -c[1], -c[2]] for c in data["coordinates"]]


_CANONICAL_RECIPES = {
    # (面数, 面の頂点数) -> レシピ
    (4, 3): _canonical_star,          # 正四面体
    (6, 4): _canonical_cross,         # 正六面体 / 直方体
    (8, 3): _canonical_octahedron,    # 正八面体
    (12, 5): _canonical_dodecahedron,  # 正十二面体
    (20, 3): _canonical_icosahedron,  # 正二十面体
}


def _arrange_canonical(graph, root_face, root_data):
    """基本形レシピで展開図を構築する。成功時は development_data、失敗時は None。"""
    sizes = {len(v) for v in graph.faces.values()}
    if len(sizes) != 1:
        return None
    recipe = _CANONICAL_RECIPES.get((graph.face_count, next(iter(sizes))))
    if recipe is None:
        return None
    builder = _CanonicalNetBuilder(graph, root_face, root_data)
    try:
        recipe(builder, root_face)
    except Exception as e:
        print(f"[Canonical] Recipe raised {e}; falling back.")
        return None
    if len(builder.dev) != graph.face_count:
        print(f"[Canonical] Placed {len(builder.dev)}/{graph.face_count}; falling back.")
        return None
    # 南北の向きの正規化 (帯型レシピの三角形形状のみ): 北極を含む面群が
    # 南極を含む面群より下に配置されていたら、全体を180度回転して「北が上」に揃える
    if (graph.face_count, next(iter(sizes))) in ((20, 3), (8, 3)):
        _normalize_north_up(graph, builder.dev)
    # 最終検証: 全ペアで重なりがないこと
    items = list(builder.dev.items())
    for idx in range(len(items)):
        for jdx in range(idx + 1, len(items)):
            probe = {'coordinates': items[jdx][1]['coordinates']}
            if _check_overlap(probe, {items[idx][0]: items[idx][1]}):
                print("[Canonical] Overlap detected in verification; falling back.")
                return None
    return builder.dev
