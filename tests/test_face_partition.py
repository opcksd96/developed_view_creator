"""面グループ分割・分割印刷シート出力のテスト。

実行方法: プロジェクトルートで `python tests/test_face_partition.py`
"""
import os
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image, PdfParser

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.pipeline_runner import PipelineRunner
from src.projection.connection_graph_service import ConnectionGraphService
from src.projection.face_arrangement import arrange_faces_generalized
from src.projection.face_partition import (
    _components,
    _face_adjacency,
    _sheet_fit_scale,
    group_bbox_with_tabs,
    partition_faces,
)
from src.shape_generator.gore_generator import GoreShapeData
from src.utils.pdf_exporter import build_sheet_pdf_bytes


class TestFacePartition(unittest.TestCase):
    def _build_dev(self, shape: str) -> dict:
        if shape == "gores":
            return GoreShapeData().generate_gores(segments=12)
        g = ConnectionGraphService.get_or_create_graph(shape)
        return arrange_faces_generalized(g, method="canonical", papercraft=True)

    def test_gores_splits_are_contiguous_balanced_and_ordered(self):
        dev = self._build_dev("gores")
        # 2x1 and 1x2 -> 6 + 6
        for cols, rows in ((2, 1), (1, 2)):
            groups = partition_faces(dev, cols, rows)
            self.assertEqual(
                [g["face_ids"] for g in groups],
                [[0, 1, 2, 3, 4, 5], [6, 7, 8, 9, 10, 11]],
            )

        # 2x2 -> 3 + 3 + 3 + 3 (no gaps, strictly west-to-east)
        groups_2x2 = partition_faces(dev, 2, 2)
        self.assertEqual(
            [g["face_ids"] for g in groups_2x2],
            [[0, 1, 2], [3, 4, 5], [6, 7, 8], [9, 10, 11]],
        )

        # 3x1 -> 4 + 4 + 4
        groups_3x1 = partition_faces(dev, 3, 1)
        self.assertEqual(
            [g["face_ids"] for g in groups_3x1],
            [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]],
        )

        # 3x2 -> 2 each
        groups_3x2 = partition_faces(dev, 3, 2)
        self.assertEqual(
            [g["face_ids"] for g in groups_3x2],
            [[0, 1], [2, 3], [4, 5], [6, 7], [8, 9], [10, 11]],
        )

    def test_all_shapes_connected_complete_unique_and_non_degrading(self):
        shapes = [
            "gores",
            "tetrahedron",
            "cube",
            "parallelepiped",
            "octahedron",
            "dodecahedron",
            "icosahedron",
            "truncated_icosahedron",
        ]
        grids = [(2, 1), (1, 2), (2, 2), (3, 1), (3, 2), (3, 3)]

        for shape in shapes:
            dev = self._build_dev(shape)
            adj = _face_adjacency(dev)
            all_fids = sorted(dev.keys())
            base_scale = _sheet_fit_scale(dev, all_fids)

            for cols, rows in grids:
                groups = partition_faces(dev, cols, rows)
                expected_k = min(len(all_fids), cols * rows)
                self.assertEqual(
                    len(groups),
                    expected_k,
                    f"{shape} {cols}x{rows}: expected {expected_k} groups, got {len(groups)}",
                )

                # Every face appears exactly once
                seen_fids = sorted(fid for g in groups for fid in g["face_ids"])
                self.assertEqual(seen_fids, all_fids, f"{shape} {cols}x{rows}: face mismatch")

                # Every (col, row) is unique
                coords = [(g["col"], g["row"]) for g in groups]
                self.assertEqual(len(coords), len(set(coords)), f"{shape} {cols}x{rows}: duplicate sheet keys")

                # Every group is a single connected component
                for g in groups:
                    comps = _components(g["face_ids"], adj)
                    self.assertEqual(
                        len(comps),
                        1,
                        f"{shape} {cols}x{rows}: disconnected group {g['face_ids']} -> {comps}",
                    )

                # Effective common A4 print scale should never shrink compared to 1-sheet print
                split_scale = min(_sheet_fit_scale(dev, g["face_ids"]) for g in groups)
                self.assertGreaterEqual(
                    split_scale + 1e-6,
                    base_scale,
                    f"{shape} {cols}x{rows}: scale regressed {split_scale} < {base_scale}",
                )

    def test_polyhedra_vertical_split_balanced(self):
        # Previously icosahedron 1x2 collapsed to 18 vs 2 and truncated_icosahedron 1x2 to 25 vs 7
        ico = self._build_dev("icosahedron")
        ico_groups = partition_faces(ico, 1, 2)
        self.assertEqual(sorted(len(g["face_ids"]) for g in ico_groups), [10, 10])

        trunc = self._build_dev("truncated_icosahedron")
        trunc_groups = partition_faces(trunc, 1, 2)
        trunc_sizes = sorted(len(g["face_ids"]) for g in trunc_groups)
        self.assertEqual(sum(trunc_sizes), 32)
        self.assertGreaterEqual(trunc_sizes[0], 12)

    def test_group_bbox_with_tabs_includes_gore_right_tab(self):
        dev = self._build_dev("gores")
        raw_x0, raw_x1, _, _ = group_bbox_with_tabs(dev, [0, 1, 2], draw_tabs=False)
        tab_x0, tab_x1, _, _ = group_bbox_with_tabs(dev, [0, 1, 2], draw_tabs=True, tab_width_ratio=0.05)
        self.assertAlmostEqual(tab_x0, raw_x0, places=6)
        self.assertGreater(tab_x1, raw_x1 + 0.05)

    def test_end_to_end_gores_split_2x2_globe_and_star(self):
        runner = PipelineRunner()
        with tempfile.TemporaryDirectory() as tmp:
            # 1. Globe mode gores 2x2
            dummy_map = os.path.join(tmp, "map.png")
            Image.new("RGB", (360, 180), (20, 40, 100)).save(dummy_map)
            globe_out = os.path.join(tmp, "globe_gores.png")
            globe_params = {
                "shape": "gores",
                "method": "bfs",
                "scale": 400,
                "speedup": 0,
                "output": globe_out,
                "input": dummy_map,
                "star_chart": False,
                "split_cols": 2,
                "split_rows": 2,
                "decorate_sheet": True,
            }
            runner.run(globe_params)
            sheet_files = globe_params.get("_sheet_files") or []
            self.assertEqual(len(sheet_files), 4)

            sheets = []
            for sf in sheet_files:
                sp = os.path.join(tmp, sf["file"])
                self.assertTrue(os.path.exists(sp))
                with Image.open(sp) as im:
                    arr = np.array(im.convert("RGB"))
                    # Outer 1px border should remain white (no clipped glue tabs!)
                    self.assertTrue(np.all(arr[0, :, :] == 255), f"Top edge clipped in {sf['file']}")
                    self.assertTrue(np.all(arr[-1, :, :] == 255), f"Bottom edge clipped in {sf['file']}")
                    self.assertTrue(np.all(arr[:, 0, :] == 255), f"Left edge clipped in {sf['file']}")
                    self.assertTrue(np.all(arr[:, -1, :] == 255), f"Right edge clipped in {sf['file']}")
                sheets.append({
                    "path": sp,
                    "col": sf["col"],
                    "row": sf["row"],
                    "px_per_unit": sf["px_per_unit"],
                })

            pdf_bytes = build_sheet_pdf_bytes(sheets, title="Gores 2x2 Test", cols=2, rows=2)
            parser = PdfParser.PdfParser(buf=bytearray(pdf_bytes))
            self.assertIsNotNone(parser.pages_ref)
            self.assertIn(b"HISTORICA  sheet 1/4", pdf_bytes)
            self.assertIn(b"HISTORICA  sheet 4/4", pdf_bytes)

            # 2. Star mode gores 2x2 (previously fell back to tiled PDF)
            star_out = os.path.join(tmp, "star_gores.png")
            star_params = {
                "shape": "gores",
                "method": "bfs",
                "scale": 500,
                "speedup": 0,
                "output": star_out,
                "star_chart": True,
                "quality": "preview",
                "mag_limit": 2.5,
                "split_cols": 2,
                "split_rows": 2,
                "decorate_sheet": True,
            }
            runner.run(star_params)
            star_sheets = star_params.get("_sheet_files") or []
            self.assertEqual(len(star_sheets), 4)
            # All star sheets should share virtually identical px_per_unit
            ppus = [s["px_per_unit"] for s in star_sheets]
            self.assertLess(max(ppus) - min(ppus), 2.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
