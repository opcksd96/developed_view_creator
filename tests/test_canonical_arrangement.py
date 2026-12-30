"""基本形 (canonical) 展開図のテスト。

各多面体 (gores 除外) について:
  - method='canonical' で全ての面が配置されること
  - どの面同士も重ならないこと
  - 2回実行して完全に同じ結果になること (決定的であること)
を確認する。従来手法 (random_walk / bfs) が壊れていないことも併せて確認する。

実行方法: プロジェクトルートで `python tests/test_canonical_arrangement.py`
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from src.projection.connection_graph_service import ConnectionGraphService
from src.projection.face_arrangement import arrange_faces_generalized, _check_overlap
from src.projection.transformation_service import TransformationService

SHAPES = [
    "tetrahedron",
    "cube",
    "parallelepiped",
    "octahedron",
    "dodecahedron",
    "icosahedron",
    "truncated_icosahedron",
]


def assert_no_overlap(dev):
    items = list(dev.items())
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            probe = {"coordinates": items[j][1]["coordinates"]}
            assert not _check_overlap(probe, {items[i][0]: items[i][1]}), (
                f"faces {items[i][0]} and {items[j][0]} overlap"
            )


def coords_of(dev):
    return {
        f: np.array([c[1:] for c in d["coordinates"]]) for f, d in dev.items()
    }


def test_shape(shape):
    graph = ConnectionGraphService.get_or_create_graph(shape)
    for papercraft in (False, True):
        dev1 = arrange_faces_generalized(
            graph, method="canonical", papercraft=papercraft
        )
        assert len(dev1) == graph.face_count, (
            f"{shape} papercraft={papercraft}: placed {len(dev1)}/{graph.face_count}"
        )
        assert_no_overlap(dev1)
        dev2 = arrange_faces_generalized(
            graph, method="canonical", papercraft=papercraft
        )
        c1, c2 = coords_of(dev1), coords_of(dev2)
        assert set(c1) == set(c2)
        for f in c1:
            assert np.allclose(c1[f], c2[f]), f"{shape}: not deterministic at face {f}"

        # Every face must map to the outward-facing sphere surface (no left-right mirror flip)
        trans = TransformationService.calculate_face_transformations(graph, dev1)
        for fid, tr in trans.items():
            R = np.array(tr["rotation_matrix"], dtype=float)
            t = np.array(tr["translation_vector"], dtype=float)
            c2d = np.array([dev1[fid]["center"][0], dev1[fid]["center"][1], 0.0])
            c3d = (c2d - t) @ R
            assert float(np.dot(np.cross(R[0], R[1]), c3d)) > 0.0, (
                f"{shape} papercraft={papercraft} face {fid}: inverted (mirrored) orientation"
            )
    print(f"OK canonical: {shape} ({graph.face_count} faces)")


def test_north_up(shape):
    """帯型レシピの三角形形状では、北極を含む面群が南極を含む面群より上に来ること。"""
    graph = ConnectionGraphService.get_or_create_graph(shape)
    dev = arrange_faces_generalized(graph, method="canonical", papercraft=False)
    zs = graph.vertices[:, 2]
    v_top = int(np.argmax(zs))
    v_bot = int(np.argmin(zs))
    north = [dev[f]["center"] for f, fv in graph.faces.items() if v_top in fv]
    south = [dev[f]["center"] for f, fv in graph.faces.items() if v_bot in fv]
    assert np.mean([c[1] for c in north]) > np.mean([c[1] for c in south]), (
        f"{shape}: north fan is not above south fan"
    )
    print(f"OK north-up: {shape}")


def test_regression():
    graph = ConnectionGraphService.get_or_create_graph("icosahedron")
    for method in ("random_walk", "bfs"):
        dev = arrange_faces_generalized(graph, method=method, papercraft=False)
        assert len(dev) == graph.face_count, f"regression: {method} placed {len(dev)}"
        assert_no_overlap(dev)
        print(f"OK regression: icosahedron method={method}")


if __name__ == "__main__":
    for shape in SHAPES:
        test_shape(shape)
    for shape in ("icosahedron", "octahedron"):
        test_north_up(shape)
    test_regression()
    print("ALL TESTS PASSED")
