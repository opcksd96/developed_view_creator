"""
展開図の面グループ分割（面同士の接合部で分割する分割印刷用）。

面そのものは決して割らず、展開図の面隣接グラフ（多面体は共有辺による木、
舟型のように赤道頂点で接する形状は共有頂点による鎖）を切断することで、
すべてのシートが「連結した連続パーツ（歯抜けなし）」かつ A4 共通スケールが
最大になるように分割する。
"""
from __future__ import annotations

import math

from src.utils.pdf_exporter import A4_PRINTABLE_HEIGHT_MM, A4_PRINTABLE_WIDTH_MM


def _face_adjacency(development_data: dict) -> dict:
    """展開図上で辺を共有する面同士の隣接関係を返す。

    舟型（gores）のように共有辺がなく赤道頂点のみで接する形状の場合は、
    共有頂点（2D座標一致）で隣接関係を構築し、それでもエッジが無い場合は
    重心座標順に接続する。
    """
    edge_to_faces: dict = {}
    for fid, info in development_data.items():
        coords = info["coordinates"]
        n = len(coords)
        for i in range(n):
            a = coords[i]
            b = coords[(i + 1) % n]
            key = tuple(sorted((
                (round(float(a[1]), 6), round(float(a[2]), 6)),
                (round(float(b[1]), 6), round(float(b[2]), 6)),
            )))
            edge_to_faces.setdefault(key, []).append(fid)

    adjacency = {fid: set() for fid in development_data}
    for fids in edge_to_faces.values():
        unique_fids = list(dict.fromkeys(fids))
        if len(unique_fids) == 2:
            a, b = unique_fids
            adjacency[a].add(b)
            adjacency[b].add(a)

    # 共有辺が存在しない場合（舟型の赤道接点など）は 2D 頂点共有で接続する
    if sum(len(v) for v in adjacency.values()) == 0 and len(development_data) > 1:
        vert_to_faces: dict = {}
        for fid, info in development_data.items():
            for c in info["coordinates"]:
                vkey = (round(float(c[1]), 5), round(float(c[2]), 5))
                vert_to_faces.setdefault(vkey, set()).add(fid)
        for fids in vert_to_faces.values():
            ordered = sorted(fids)
            if len(ordered) == 2:
                a, b = ordered
                adjacency[a].add(b)
                adjacency[b].add(a)

    # それでも非連結（孤立面のみ）の場合は重心 X 順に鎖状接続する
    if sum(len(v) for v in adjacency.values()) == 0 and len(development_data) > 1:
        order = sorted(
            development_data.keys(),
            key=lambda f: (
                round(float(development_data[f]["center"][0]), 6),
                -round(float(development_data[f]["center"][1]), 6),
            ),
        )
        for a, b in zip(order, order[1:]):
            adjacency[a].add(b)
            adjacency[b].add(a)

    return adjacency


def _components(members: list, adjacency: dict) -> list:
    member_set = set(members)
    seen = set()
    comps = []
    for fid in members:
        if fid in seen:
            continue
        stack = [fid]
        comp = []
        seen.add(fid)
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for nb in adjacency[cur]:
                if nb in member_set and nb not in seen:
                    seen.add(nb)
                    stack.append(nb)
        comps.append(comp)
    return comps


def group_bbox(development_data: dict, face_ids: list) -> tuple[float, float, float, float]:
    """指定面群の2Dバウンディングボックス (x_min, x_max, y_min, y_max) を返す。"""
    xs, ys = [], []
    for fid in face_ids:
        for c in development_data[fid]["coordinates"]:
            xs.append(float(c[1]))
            ys.append(float(c[2]))
    return min(xs), max(xs), min(ys), max(ys)


def group_bbox_with_tabs(
    development_data: dict,
    face_ids: list,
    draw_tabs: bool = True,
    tab_width_ratio: float = 0.15,
    suppress_tab_edges: set | None = None,
    mirror_x: bool = False,
    full_x_sum: float | None = None,
) -> tuple[float, float, float, float]:
    """指定面群のポリゴン頂点と、実際に描画されるのりしろ頂点を含む2Dバウンディングボックスを返す。

    mirror_x=True の場合は `x -> full_x_sum - x` で反転後のキャンバス座標系で計算する。
    """
    suppress = suppress_tab_edges or set()

    def to_x(x: float) -> float:
        if mirror_x and full_x_sum is not None:
            return full_x_sum - x
        return x

    xs: list[float] = []
    ys: list[float] = []
    edge_counts_2d: dict = {}
    edge_groups_3d: dict = {}

    for fid in face_ids:
        finfo = development_data[fid]
        coords = finfo["coordinates"]
        cx = to_x(float(finfo["center"][0]))
        cy = float(finfo["center"][1])
        n = len(coords)
        for i in range(n):
            v1_id, v1_x, v1_y = coords[i][0], to_x(float(coords[i][1])), float(coords[i][2])
            v2_id, v2_x, v2_y = (
                coords[(i + 1) % n][0],
                to_x(float(coords[(i + 1) % n][1])),
                float(coords[(i + 1) % n][2]),
            )
            xs.append(v1_x)
            ys.append(v1_y)
            if draw_tabs:
                key_2d = tuple(sorted(((round(v1_x, 6), round(v1_y, 6)), (round(v2_x, 6), round(v2_y, 6)))))
                edge_counts_2d[key_2d] = edge_counts_2d.get(key_2d, 0) + 1
                key_3d = tuple(sorted((int(v1_id), int(v2_id))))
                edge_groups_3d.setdefault(key_3d, []).append((finfo, v1_x, v1_y, v2_x, v2_y, cx, cy, key_2d))

    if draw_tabs:
        drawn_tabs_3d: set = set()
        for key_3d, occs in edge_groups_3d.items():
            for finfo, v1x, v1y, v2x, v2y, cx, cy, key_2d in occs:
                if (
                    edge_counts_2d[key_2d] != 1
                    or key_3d in drawn_tabs_3d
                    or key_3d in suppress
                ):
                    continue
                if finfo.get("type") == "gore-segment":
                    mid_x = (v1x + v2x) / 2.0
                    layout_center_x = finfo.get("layout_center_lon", 0.0) * finfo.get("scale_fact", 1.0)
                    if mid_x < layout_center_x:
                        continue
                drawn_tabs_3d.add(key_3d)
                vx, vy = v2x - v1x, v2y - v1y
                vec_len = math.hypot(vx, vy)
                if vec_len < 1e-8:
                    continue
                ux, uy = vx / vec_len, vy / vec_len
                mid_x, mid_y = (v1x + v2x) / 2.0, (v1y + v2y) / 2.0
                nx, ny = -uy, ux
                if nx * (mid_x - cx) + ny * (mid_y - cy) < 0.0:
                    nx, ny = -nx, -ny
                tab_h = vec_len * tab_width_ratio
                if finfo.get("type") == "gore-segment":
                    gore_xs = [float(c[1]) for c in finfo["coordinates"]]
                    tab_h = max(tab_h, (max(gore_xs) - min(gore_xs)) * 0.25)
                tab_taper = min(tab_h * 0.5, vec_len * 0.45)
                t1x = v1x + nx * tab_h + ux * tab_taper
                t1y = v1y + ny * tab_h + uy * tab_taper
                t2x = v2x + nx * tab_h - ux * tab_taper
                t2y = v2y + ny * tab_h - uy * tab_taper
                xs.extend((t1x, t2x))
                ys.extend((t1y, t2y))

    return min(xs), max(xs), min(ys), max(ys)


def _sheet_fit_scale(
    development_data: dict,
    face_ids: list,
    draw_tabs: bool = True,
    tab_width_ratio: float = 0.15,
) -> float:
    """面グループを A4 有効領域（縦横自動選択）に収めたときの最大スケール (mm/unit) を返す。"""
    x0, x1, y0, y1 = group_bbox_with_tabs(
        development_data,
        face_ids,
        draw_tabs=draw_tabs,
        tab_width_ratio=tab_width_ratio,
    )
    w = max(x1 - x0, 1e-6)
    h = max(y1 - y0, 1e-6)
    land = min(A4_PRINTABLE_WIDTH_MM / w, A4_PRINTABLE_HEIGHT_MM / h)
    port = min(A4_PRINTABLE_HEIGHT_MM / w, A4_PRINTABLE_WIDTH_MM / h)
    return max(land, port)


def _is_path_graph(adjacency: dict) -> bool:
    n = len(adjacency)
    if n <= 1:
        return True
    degs = [len(v) for v in adjacency.values()]
    if max(degs) > 2 or degs.count(1) != 2:
        return False
    start = next(f for f, v in adjacency.items() if len(v) == 1)
    seen = {start}
    stack = [start]
    while stack:
        cur = stack.pop()
        for nb in adjacency[cur]:
            if nb not in seen:
                seen.add(nb)
                stack.append(nb)
    return len(seen) == n


def _ordered_path(development_data: dict, adjacency: dict) -> list:
    ends = [f for f, v in adjacency.items() if len(v) == 1]
    ends.sort(
        key=lambda f: (
            round(float(development_data[f]["center"][0]), 6),
            -round(float(development_data[f]["center"][1]), 6),
        )
    )
    order = [ends[0]]
    prev, cur = None, ends[0]
    while True:
        nxts = [nb for nb in adjacency[cur] if nb != prev]
        if not nxts:
            break
        prev, cur = cur, nxts[0]
        order.append(cur)
    return order


def _partition_path_dp(
    development_data: dict,
    order: list,
    k: int,
    draw_tabs: bool,
    tab_width_ratio: float,
) -> list[list]:
    """鎖状（パス）グラフを k 個の連続区間に動的計画法で最適分割する。"""
    n = len(order)
    k = max(1, min(n, k))
    seg_scale: dict[tuple[int, int], float] = {}
    for i in range(n):
        for j in range(i + 1, n + 1):
            seg_scale[(i, j)] = _sheet_fit_scale(
                development_data, order[i:j], draw_tabs=draw_tabs, tab_width_ratio=tab_width_ratio
            )

    target_len = n / float(k)
    # 評価優先順: (全シート最小スケール最大化, 最大偏り最小化, 二乗誤差最小化)
    dp: list[dict[int, tuple]] = [{} for _ in range(k + 1)]
    for j in range(1, n + 1):
        s = round(seg_scale[(0, j)], 2)
        diff = j - target_len
        dp[1][j] = (s, -round(abs(diff), 6), -round(diff * diff, 6), 0)

    for m in range(2, k + 1):
        for j in range(m, n + 1):
            best = None
            for i in range(m - 1, j):
                prev_entry = dp[m - 1].get(i)
                if prev_entry is None:
                    continue
                prev_s, prev_mdev, prev_sq, _ = prev_entry
                cur_s = round(seg_scale[(i, j)], 2)
                diff = (j - i) - target_len
                cand = (
                    min(prev_s, cur_s),
                    min(prev_mdev, -round(abs(diff), 6)),
                    round(prev_sq - diff * diff, 6),
                    i,
                )
                if best is None or cand > best:
                    best = cand
            if best is not None:
                dp[m][j] = best

    parts: list[list] = []
    cur = n
    for m in range(k, 0, -1):
        prev = dp[m][cur][3]
        parts.append(sorted(order[prev:cur]))
        cur = prev
    parts.reverse()
    return parts


def _split_bridge_candidates(comp_ids: list, adjacency: dict) -> list[tuple[list, list]]:
    """連結成分 comp_ids の橋（切ると2連結成分に分かれる辺）による全二分割候補を返す。"""
    comp_set = set(comp_ids)
    edges = [
        (u, v)
        for u in sorted(comp_ids)
        for v in sorted(adjacency[u])
        if v in comp_set and u < v
    ]
    splits: list[tuple[list, list]] = []
    for u, v in edges:
        seen = {u}
        stack = [u]
        while stack:
            cur = stack.pop()
            for nb in adjacency[cur]:
                if nb in comp_set and nb not in seen and not (
                    (cur == u and nb == v) or (cur == v and nb == u)
                ):
                    seen.add(nb)
                    stack.append(nb)
        if len(seen) == len(comp_set):
            continue
        splits.append((sorted(seen), sorted(comp_set - seen)))
    return splits


def _sort_groups_reading_order(development_data: dict, parts: list[list]) -> list[list]:
    """面グループ群を空間的な読み順（1次元は左→右、2次元は上→下・左→右）に並べる。"""
    if len(parts) <= 1:
        return parts

    g_centers = {}
    for idx, fids in enumerate(parts):
        x0, x1, y0, y1 = group_bbox(development_data, fids)
        g_centers[idx] = ((x0 + x1) / 2.0, (y0 + y1) / 2.0, y1 - y0)

    ys = [v[1] for v in g_centers.values()]
    y_span = max(ys) - min(ys)
    avg_h = sum(v[2] for v in g_centers.values()) / len(parts)

    # Y 方向の重心差が無視できる（横1列配置、例: 舟型）なら単純に左→右へ並べる
    if y_span <= max(1e-5, avg_h * 0.25):
        order = sorted(range(len(parts)), key=lambda i: (round(g_centers[i][0], 6), -round(g_centers[i][1], 6)))
        return [parts[i] for i in order]

    # 2次元配置: Y（上→下）の帯ごとにまとめ、帯内は X（左→右）
    band_tol = max(1e-4, avg_h * 0.45)
    by_y = sorted(range(len(parts)), key=lambda i: (-g_centers[i][1], g_centers[i][0]))
    bands: list[list[int]] = []
    for idx in by_y:
        cy = g_centers[idx][1]
        if not bands:
            bands.append([idx])
        else:
            ref_y = sum(g_centers[j][1] for j in bands[-1]) / len(bands[-1])
            if abs(cy - ref_y) <= band_tol:
                bands[-1].append(idx)
            else:
                bands.append([idx])
    ordered_indices: list[int] = []
    for b in bands:
        b.sort(key=lambda i: (round(g_centers[i][0], 6), -round(g_centers[i][1], 6)))
        ordered_indices.extend(b)
    return [parts[i] for i in ordered_indices]


def partition_faces(
    development_data: dict,
    cols: int,
    rows: int,
    draw_tabs: bool = True,
    tab_width_ratio: float | None = None,
) -> list:
    """
    面を最大 cols×rows 個の連結な面グループに分割する。

    Returns:
        [{'col': int, 'row': int, 'face_ids': [...]}, ...]
        読み順（上→下、左→右）でソート済み。各要素の (col, row) は一意。
    """
    cols = max(1, int(cols))
    rows = max(1, int(rows))
    face_ids = sorted(development_data.keys())
    target_k = max(1, min(len(face_ids), cols * rows))
    if not face_ids or target_k == 1:
        return [{"col": 0, "row": 0, "face_ids": face_ids}]

    is_gore = any(info.get("type") == "gore-segment" for info in development_data.values())
    if tab_width_ratio is None:
        tab_width_ratio = 0.05 if is_gore else 0.15

    adjacency = _face_adjacency(development_data)

    if _is_path_graph(adjacency):
        order = _ordered_path(development_data, adjacency)
        parts = _partition_path_dp(development_data, order, target_k, draw_tabs, tab_width_ratio)
    else:
        scale_cache: dict[tuple, float] = {}

        def cached_scale(fids: list) -> float:
            key = tuple(fids)
            val = scale_cache.get(key)
            if val is None:
                val = _sheet_fit_scale(
                    development_data, fids, draw_tabs=draw_tabs, tab_width_ratio=tab_width_ratio
                )
                scale_cache[key] = val
            return val

        # 初期連結成分を取得
        parts = [sorted(c) for c in _components(face_ids, adjacency)]

        # 貪欲二分割: 最もスケールが小さい（A4 印刷時のボトルネックとなる）連結成分を最適辺で切る
        while len(parts) < target_k:
            splittable = [
                (i, round(cached_scale(p), 2), -len(p))
                for i, p in enumerate(parts)
                if len(p) > 1
            ]
            if not splittable:
                break
            splittable.sort(key=lambda t: (t[1], t[2]))
            best_split = None
            chosen_idx = None
            for idx, _, _ in splittable:
                candidates = _split_bridge_candidates(parts[idx], adjacency)
                if not candidates:
                    continue
                chosen_idx = idx
                best_key = None
                for pa, pb in candidates:
                    sa = cached_scale(pa)
                    sb = cached_scale(pb)
                    key = (
                        round(min(sa, sb), 2),
                        -abs(len(pa) - len(pb)),
                        round(max(sa, sb), 2),
                    )
                    if best_key is None or key > best_key:
                        best_key = key
                        best_split = (pa, pb)
                break
            if best_split is None or chosen_idx is None:
                break
            parts.pop(chosen_idx)
            parts.extend(best_split)

        # 局所改善: 隣接する2グループのペアを統合して再分割し、全体スケールと均等性を改善
        if len(parts) > 1:
            target_len = len(face_ids) / float(len(parts))

            def eval_parts(curr_parts: list[list]) -> tuple:
                scales = [cached_scale(p) for p in curr_parts]
                sq_dev = sum((len(p) - target_len) ** 2 for p in curr_parts)
                return (round(min(scales), 2), -round(sq_dev, 4), round(sum(scales), 2))

            for _ in range(12):
                improved = False
                cur_score = eval_parts(parts)
                for i in range(len(parts)):
                    set_i = set(parts[i])
                    for j in range(i + 1, len(parts)):
                        set_j = set(parts[j])
                        if not any(nb in set_j for u in set_i for nb in adjacency[u]):
                            continue
                        merged = sorted(set_i | set_j)
                        best_pair = None
                        best_sc = cur_score
                        for pa, pb in _split_bridge_candidates(merged, adjacency):
                            trial = [parts[m] for m in range(len(parts)) if m not in (i, j)] + [pa, pb]
                            sc = eval_parts(trial)
                            if sc > best_sc:
                                best_sc = sc
                                best_pair = (pa, pb)
                        if best_pair is not None:
                            parts[i], parts[j] = best_pair
                            cur_score = best_sc
                            improved = True
                if not improved:
                    break

    ordered_parts = _sort_groups_reading_order(development_data, parts)
    return [
        {"col": idx, "row": 0, "face_ids": fids}
        for idx, fids in enumerate(ordered_parts)
    ]
