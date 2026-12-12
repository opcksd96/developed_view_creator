"""
展開図の面グループ分割（面同士の接合部で分割する分割印刷用）。

面の重心位置で cols×rows のグリッドに割り当てたうえで、各グループが
展開図上で連結になるよう、孤立した小成分を隣接グループへ移す。
面そのものは決して割らないため、各シートは面の辺（接合部）で
切り分けられ、分割境界には通常ののりしろが付く。
"""
from __future__ import annotations


def _face_adjacency(development_data: dict) -> dict:
    """展開図上で辺を共有する面同士の隣接関係を返す。"""
    edge_to_faces: dict = {}
    for fid, info in development_data.items():
        coords = info["coordinates"]
        n = len(coords)
        for i in range(n):
            a = coords[i]
            b = coords[(i + 1) % n]
            key = tuple(sorted((
                (round(a[1], 6), round(a[2], 6)),
                (round(b[1], 6), round(b[2], 6)),
            )))
            edge_to_faces.setdefault(key, []).append(fid)
    adjacency = {fid: set() for fid in development_data}
    for fids in edge_to_faces.values():
        if len(fids) == 2 and fids[0] != fids[1]:
            adjacency[fids[0]].add(fids[1])
            adjacency[fids[1]].add(fids[0])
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


def partition_faces(development_data: dict, cols: int, rows: int) -> list:
    """
    面を cols×rows のグループに分割する。

    Returns:
        [{'col': int, 'row': int, 'face_ids': [...]}, ...]
        col は左から、row は上から数えたグリッド位置（0始まり）。
        空のグリッド位置は含まれない。読み順（row, col）でソート済み。
    """
    cols = max(1, int(cols))
    rows = max(1, int(rows))
    face_ids = list(development_data.keys())
    if not face_ids or (cols == 1 and rows == 1):
        return [{"col": 0, "row": 0, "face_ids": face_ids}]

    centers = {fid: development_data[fid]["center"][:2] for fid in face_ids}
    xs = [c[0] for c in centers.values()]
    ys = [c[1] for c in centers.values()]
    x_lo, x_hi = min(xs), max(xs)
    y_lo, y_hi = min(ys), max(ys)

    def bucket(v: float, lo: float, hi: float, n: int) -> int:
        if hi <= lo or n <= 1:
            return 0
        return min(n - 1, int((v - lo) / (hi - lo) * n))

    # row は下から数える（開発座標はy上向き）。表示用に後で反転する。
    assign = {
        fid: (bucket(c[0], x_lo, x_hi, cols), bucket(c[1], y_lo, y_hi, rows))
        for fid, c in centers.items()
    }

    adjacency = _face_adjacency(development_data)

    # 各グループが連結になるよう孤立成分を隣接グループへ移す
    for _ in range(20):
        groups: dict = {}
        for fid, g in assign.items():
            groups.setdefault(g, []).append(fid)
        changed = False
        for g, members in groups.items():
            comps = _components(members, adjacency)
            if len(comps) <= 1:
                continue
            comps.sort(key=len, reverse=True)
            for comp in comps[1:]:
                votes: dict = {}
                for fid in comp:
                    for nb in adjacency[fid]:
                        if assign[nb] != g:
                            votes[assign[nb]] = votes.get(assign[nb], 0) + 1
                if votes:
                    target = max(votes, key=votes.get)
                    for fid in comp:
                        assign[fid] = target
                    changed = True
        if not changed:
            break

    groups = {}
    for fid, g in assign.items():
        groups.setdefault(g, []).append(fid)

    result = [
        {"col": c, "row": rows - 1 - r, "face_ids": sorted(members)}
        for (c, r), members in groups.items()
        if members
    ]
    result.sort(key=lambda g: (g["row"], g["col"]))
    return result


def group_bbox(development_data: dict, face_ids: list) -> tuple:
    """指定面群の2Dバウンディングボックス (x_min, x_max, y_min, y_max) を返す。"""
    xs, ys = [], []
    for fid in face_ids:
        for c in development_data[fid]["coordinates"]:
            xs.append(c[1])
            ys.append(c[2])
    return min(xs), max(xs), min(ys), max(ys)
