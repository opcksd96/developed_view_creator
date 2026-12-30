"""縁取り線の解像度スケーリングおよび ON/OFF 切替のテスト。

実行方法: プロジェクトルートで `python tests/test_border_options.py`
"""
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
from src.projection.projector import DymaxionProjector
from src.projection.transformation_service import TransformationService


class TestBorderOptions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        graph = ConnectionGraphService.get_or_create_graph("cube")
        cls.dev = arrange_faces_generalized(graph, method="canonical", papercraft=True)
        cls.trans = TransformationService.calculate_face_transformations(graph, cls.dev)
        cls.solid_im = Image.new("RGB", (360, 180), (40, 120, 210))

    def _render_cube(self, width: int, draw_border: bool, draw_tabs: bool, border_width: int = 3) -> np.ndarray:
        xs = [c[1] for info in self.dev.values() for c in info["coordinates"]]
        ys = [c[2] for info in self.dev.values() for c in info["coordinates"]]
        plot_sx = (max(xs) - min(xs)) * 1.15
        plot_sy = (max(ys) - min(ys)) * 1.15
        cx = (min(xs) + max(xs)) / 2.0
        cy = (min(ys) + max(ys)) / 2.0
        height = int(round(width / (plot_sx / plot_sy)))
        with tempfile.TemporaryDirectory() as tmp:
            out_path = os.path.join(tmp, "out.png")
            return DymaxionProjector(self.trans, 1.0).project(
                self.solid_im,
                {
                    "output_image_path": out_path,
                    "projection": "equirectangular",
                    "plot_size_x": plot_sx,
                    "plot_size_y": plot_sy,
                    "dymax_xsize": width,
                    "dymax_ysize": height,
                    "plot_area_center_x": cx,
                    "plot_area_center_y": cy,
                    "bg_color": (255, 255, 255),
                    "draw_border": draw_border,
                    "border_width": border_width,
                    "draw_tabs": draw_tabs,
                    "decorate_sheet": False,
                },
                development_data=self.dev,
            )

    def test_border_off_draws_no_black_outline(self):
        # Border OFF + tabs OFF: zero pure-black border pixels
        arr_no_tabs = self._render_cube(width=500, draw_border=False, draw_tabs=False)
        black_px = int(np.sum(np.all(arr_no_tabs == np.array([0, 0, 0]), axis=-1)))
        self.assertEqual(black_px, 0)

        # Border OFF + tabs ON: tabs still rendered in grey, no black outline
        arr_with_tabs = self._render_cube(width=500, draw_border=False, draw_tabs=True)
        black_px_tabs = int(np.sum(np.all(arr_with_tabs == np.array([0, 0, 0]), axis=-1)))
        grey_px_tabs = int(np.sum(np.all(arr_with_tabs == np.array([200, 200, 200]), axis=-1)))
        self.assertEqual(black_px_tabs, 0)
        self.assertGreater(grey_px_tabs, 200)

        # Border ON: black outline pixels present
        arr_border_on = self._render_cube(width=500, draw_border=True, draw_tabs=False)
        black_px_on = int(np.sum(np.all(arr_border_on == np.array([0, 0, 0]), axis=-1)))
        self.assertGreater(black_px_on, 500)

    def test_border_width_scales_with_resolution(self):
        # Compare border-pixel fraction at low res (600px) vs high res (2400px).
        # With fixed 3px width, 600px had ~4x thicker relative borders than 2400px.
        # With resolution scaling, relative border thickness stays proportional.
        low = self._render_cube(width=600, draw_border=True, draw_tabs=False, border_width=3)
        high = self._render_cube(width=2400, draw_border=True, draw_tabs=False, border_width=3)

        low_ratio = float(np.mean(np.all(low == np.array([0, 0, 0]), axis=-1)))
        high_ratio = float(np.mean(np.all(high == np.array([0, 0, 0]), axis=-1)))

        self.assertGreater(low_ratio, 0.0)
        self.assertGreater(high_ratio, 0.0)
        # Relative thickness ratio should stay within 1.8x (previously ~4.0x)
        self.assertLess(low_ratio / high_ratio, 1.8)

    def test_pipeline_draw_border_toggle_globe_and_star(self):
        runner = PipelineRunner()
        with tempfile.TemporaryDirectory() as tmp:
            dummy_map = os.path.join(tmp, "map.png")
            self.solid_im.save(dummy_map)

            # Globe mode: draw_border=False
            globe_out = os.path.join(tmp, "globe_noborder.png")
            runner.run({
                "shape": "tetrahedron",
                "method": "canonical",
                "scale": 500,
                "speedup": 0,
                "output": globe_out,
                "input": dummy_map,
                "star_chart": False,
                "no_tabs": True,
                "draw_border": False,
                "decorate_sheet": False,
            })
            with Image.open(globe_out) as im:
                arr = np.array(im.convert("RGB"))
                self.assertEqual(int(np.sum(np.all(arr == np.array([0, 0, 0]), axis=-1))), 0)

            # Star mode: draw_border=False (no stars via mag_limit=-5 so any black would be border)
            star_out = os.path.join(tmp, "star_noborder.png")
            runner.run({
                "shape": "tetrahedron",
                "method": "canonical",
                "scale": 600,
                "speedup": 0,
                "output": star_out,
                "star_chart": True,
                "quality": "preview",
                "mag_limit": -5.0,
                "no_tabs": True,
                "draw_border": False,
                "decorate_sheet": False,
            })
            with Image.open(star_out) as im:
                arr = np.array(im.convert("RGB"))
                self.assertEqual(int(np.sum(np.all(arr == np.array([0, 0, 0]), axis=-1))), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
