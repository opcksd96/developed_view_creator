"""星図ドットのピンホール穿孔サイズおよび分割シート間スケール一致のテスト。

実行方法: プロジェクトルートで `python tests/test_star_dot_size.py`
"""
import math
import os
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.pipeline_runner import PipelineRunner
from src.projection.connection_graph_service import ConnectionGraphService
from src.projection.face_arrangement import arrange_faces_generalized
from src.projection.transformation_service import TransformationService
from src.projection.vector_star_projector import (
    VectorStarProjector,
    compute_star_radius_px,
)
from src.utils.pdf_exporter import (
    A4_PRINTABLE_HEIGHT_MM,
    A4_PRINTABLE_WIDTH_MM,
    compute_a4_landscape_scale_mm_per_px,
)


class TestStarDotSize(unittest.TestCase):
    def test_star_radius_physical_mm_and_monotonic(self):
        # Reference: A4 printable long edge (287mm) == 2000 * res_factor px
        res_factor = 1.3
        a4_long_px = 2000.0 * res_factor
        mm_per_px = A4_PRINTABLE_WIDTH_MM / a4_long_px

        mags = [-1.5, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
        diams_mm = [2.0 * compute_star_radius_px(m, res_factor) * mm_per_px for m in mags]

        # Monotonically non-increasing with magnitude
        for a, b in zip(diams_mm, diams_mm[1:]):
            self.assertGreaterEqual(a, b)

        # Expected approximate pinhole diameters (mm)
        by_mag = dict(zip(mags, diams_mm))
        self.assertAlmostEqual(by_mag[-1.5], 1.9, delta=0.15)
        self.assertAlmostEqual(by_mag[0.0], 1.5, delta=0.15)
        self.assertAlmostEqual(by_mag[2.0], 1.0, delta=0.15)
        self.assertAlmostEqual(by_mag[5.0], 0.35, delta=0.1)

    def test_split_2x1_star_dot_diameter_matches_single_sheet(self):
        # Project a single 0-mag star onto truncated_icosahedron (1x1 vs 2x1)
        # and verify physical printed dot diameter on A4 does not inflate when split.
        graph = ConnectionGraphService.get_or_create_graph("truncated_icosahedron")
        dev = arrange_faces_generalized(graph, method="canonical", papercraft=True)
        trans = TransformationService.calculate_face_transformations(graph, dev)

        # Place star directly at the target center (RA=180, Dec=0) -> hits near center face
        single_star = [{"id": 999999, "ra": 180.0, "dec": 0.0, "mag": 0.0}]
        cache_data = {"stars": single_star, "const_lines": []}
        runner = PipelineRunner()

        def measure_star_diam_mm(img_path: str, mm_per_px: float) -> float:
            with Image.open(img_path) as im:
                arr = np.array(im.convert("RGB"))
            dark_px = int(np.sum(np.all(arr < 60, axis=-1)))
            if dark_px == 0:
                return 0.0
            return 2.0 * math.sqrt(dark_px / math.pi) * mm_per_px

        with tempfile.TemporaryDirectory() as tmp:
            # 1) Single 1x1 sheet (undecorated so we measure raw star disc directly)
            out_1x1 = os.path.join(tmp, "star_1x1.png")
            proj_1x1 = VectorStarProjector(trans, dev, shape="truncated_icosahedron")
            base_opts = {
                "output_image_path": out_1x1,
                "offset_lat": 0.0,
                "offset_lon": 0.0,
                "mag_limit": 3.0,
                "show_names": False,
                "show_constellation_names": False,
                "add_grid": False,
                "quality": "medium",
                "scale": 300,
                "draw_border": False,
                "draw_tabs": False,
                "decorate_sheet": False,
            }
            proj_1x1.project(single_star, [], base_opts)
            with Image.open(out_1x1) as im:
                mm_per_px_1 = compute_a4_landscape_scale_mm_per_px(im.width, im.height)
            d_1x1 = measure_star_diam_mm(out_1x1, mm_per_px_1)
            self.assertGreater(d_1x1, 0.8)
            self.assertLess(d_1x1, 2.0)

            # 2) Split 2x1 sheets via PipelineRunner._render_split_sheets_star
            out_2x1 = os.path.join(tmp, "star_2x1.png")
            params_2x1 = {"split_cols": 2, "split_rows": 1}
            opts_2x1 = dict(base_opts)
            opts_2x1["output_image_path"] = out_2x1
            runner._render_split_sheets_star(
                params_2x1,
                opts_2x1,
                proj_1x1,
                dev,
                cache_data,
                out_2x1,
                lambda _p, _m: None,
            )
            sheet_files = params_2x1.get("_sheet_files") or []
            self.assertEqual(len(sheet_files), 2)

            # Verify common px_per_unit across all sheets
            ppus = [sf["px_per_unit"] for sf in sheet_files]
            self.assertLess(max(ppus) - min(ppus), 2.0)

            # Compute common A4 mm_per_unit just like build_sheet_pdf_bytes
            sheet_sizes = []
            for sf in sheet_files:
                sp = os.path.join(tmp, sf["file"])
                with Image.open(sp) as im:
                    sheet_sizes.append((sp, im.width, im.height, sf["px_per_unit"]))
            mm_per_unit = min(
                min(
                    (A4_PRINTABLE_WIDTH_MM if w >= h else A4_PRINTABLE_HEIGHT_MM) / (w / ppu),
                    (A4_PRINTABLE_HEIGHT_MM if w >= h else A4_PRINTABLE_WIDTH_MM) / (h / ppu),
                )
                for _sp, w, h, ppu in sheet_sizes
            )

            diams_2x1 = [
                measure_star_diam_mm(sp, mm_per_unit / ppu)
                for sp, _w, _h, ppu in sheet_sizes
            ]
            d_star = max(diams_2x1)
            self.assertGreater(d_star, 0.8)
            self.assertLess(d_star, 2.0)
            self.assertAlmostEqual(d_star, d_1x1, delta=0.35)


if __name__ == "__main__":
    unittest.main(verbosity=2)
