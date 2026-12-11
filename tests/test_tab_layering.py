"""
ペーパークラフトののりしろ（Glue Tabs）が投影面の背面側に描画され、
隣接する投影面のテクスチャや星図と重ならないことを検証するテスト。
"""
import os
import sys
import tempfile
import unittest

import matplotlib.path as mpath
import numpy as np
from PIL import Image, ImageDraw

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, _ROOT)

from src.image_processor.projector import DymaxionProjector as LegacyDymaxionProjector
from src.projection.connection_graph_service import ConnectionGraphService
from src.projection.face_arrangement import (
    arrange_faces_generalized,
    calculate_y_limits_generalized,
)
from src.projection.projector import DymaxionProjector
from src.projection.transformation_service import TransformationService
from src.projection.vector_star_projector import VectorStarProjector


def _build_shape_data(shape: str):
    graph = ConnectionGraphService.get_or_create_graph(shape)
    avg_r = np.mean([
        np.linalg.norm(np.mean([graph.vertices[v] for v in face], axis=0))
        for face in graph.faces.values()
    ])
    inner_radii = {}
    for face in graph.faces.values():
        n = len(face)
        if n not in inner_radii:
            pts = [graph.vertices[v] for v in face]
            c = np.mean(pts, axis=0)
            inner_radii[n] = np.linalg.norm(pts[0] - c) * np.cos(np.pi / n)
    dev_data = arrange_faces_generalized(
        graph,
        method="canonical",
        y_limits=calculate_y_limits_generalized(avg_r),
        papercraft=True,
        inner_radii=inner_radii,
    )
    transformations = TransformationService.calculate_face_transformations(graph, dev_data)
    return dev_data, transformations


def _compute_bounds(dev_data, zoom=1.12, width=600):
    xs = [c[1] for info in dev_data.values() for c in info["coordinates"]]
    ys = [c[2] for info in dev_data.values() for c in info["coordinates"]]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)
    plot_size_x = (x_max - x_min) * zoom
    plot_size_y = (y_max - y_min) * zoom
    plot_cx = (x_min + x_max) / 2.0
    plot_cy = (y_min + y_max) / 2.0
    height = int(width / (plot_size_x / plot_size_y))
    return plot_size_x, plot_size_y, plot_cx, plot_cy, width, height


def _build_faces_mask(dev_data, plot_size_x, plot_size_y, plot_cx, plot_cy, width, height):
    x_indices = np.arange(width)
    y_indices = np.arange(height)
    xv, yv = np.meshgrid(x_indices, y_indices)
    plane_x = ((xv - width / 2) / width) * plot_size_x + plot_cx
    plane_y = ((height / 2 - yv) / height) * plot_size_y + plot_cy
    points = np.vstack((plane_x.flatten(), plane_y.flatten())).T

    combined = np.zeros((height, width), dtype=bool)
    for info in dev_data.values():
        verts = np.array([[c[1], c[2]] for c in info["coordinates"]])
        combined |= mpath.Path(verts).contains_points(points).reshape(height, width)
    return combined


class TestTabLayering(unittest.TestCase):
    """のりしろが投影面の背面側に描画されることを検証する"""

    @classmethod
    def setUpClass(cls):
        # 正十二面体は五角形同士のV字谷間で多数のりしろが他面領域と交差する
        cls.dev_data, cls.transformations = _build_shape_data("dodecahedron")
        # 投影面を容易に識別できる鮮明な単色入力画像（のりしろ色 (200,200,200) や白と明確に異なる）
        cls.solid_im = Image.new("RGB", (360, 180), (30, 110, 210))

    def test_globe_projector_tabs_behind_faces(self):
        """DymaxionProjector: のりしろが投影面のテクスチャを一切上書きしないこと"""
        plot_sx, plot_sy, cx, cy, w, h = _compute_bounds(self.dev_data, width=500)
        faces_mask = _build_faces_mask(self.dev_data, plot_sx, plot_sy, cx, cy, w, h)

        with tempfile.TemporaryDirectory() as tmpdir:
            base_opts = {
                "projection": "equirectangular",
                "plot_size_x": plot_sx,
                "plot_size_y": plot_sy,
                "dymax_xsize": w,
                "dymax_ysize": h,
                "plot_area_center_x": cx,
                "plot_area_center_y": cy,
                "bg_color": (255, 255, 255),
                "draw_border": False,
                "decorate_sheet": False,
            }
            projector = DymaxionProjector(self.transformations, earth_radius=1.0)

            res_no_tabs = projector.project(
                self.solid_im,
                {**base_opts, "output_image_path": os.path.join(tmpdir, "no_tabs.png"), "draw_tabs": False},
                development_data=self.dev_data,
            )
            res_with_tabs = projector.project(
                self.solid_im,
                {**base_opts, "output_image_path": os.path.join(tmpdir, "with_tabs.png"), "draw_tabs": True},
                development_data=self.dev_data,
            )

        # 投影面の全ピクセルはのりしろ有無で完全一致する（背面に回っている証拠）
        np.testing.assert_array_equal(
            res_with_tabs[faces_mask],
            res_no_tabs[faces_mask],
            err_msg="のりしろが投影面の前面に上書きされています",
        )

        # 投影面の外側にはのりしろ色 (200, 200, 200) が描画されていること
        outside = res_with_tabs[~faces_mask]
        tab_pixels = np.all(outside == np.array([200, 200, 200]), axis=-1)
        self.assertGreater(int(np.sum(tab_pixels)), 500, "外側ののりしろが描画されていません")

    def test_vector_star_projector_tabs_behind_faces(self):
        """VectorStarProjector: のりしろが投影面の背面側に隠れ、面内の星図・グリッドを覆わないこと"""
        projector = VectorStarProjector(self.transformations, self.dev_data, shape="dodecahedron")
        with tempfile.TemporaryDirectory() as tmpdir:
            base_opts = {
                "quality": "preview",
                "scale": 600,
                "add_grid": True,
                "draw_border": False,
                "decorate_sheet": False,
                "bg_color": (255, 255, 255),
            }
            res_no_tabs = projector.project(
                [], [], {**base_opts, "output_image_path": os.path.join(tmpdir, "star_no_tabs.png"), "draw_tabs": False}
            )
            res_with_tabs = projector.project(
                [], [], {**base_opts, "output_image_path": os.path.join(tmpdir, "star_with_tabs.png"), "draw_tabs": True}
            )

        h, w, _ = res_with_tabs.shape
        zoom = 1.12
        plot_sx = max((projector.x_max - projector.x_min) * zoom, 1e-6)
        plot_sy = max((projector.y_max - projector.y_min) * zoom, 1e-6)
        plot_cx = (projector.x_min + projector.x_max) / 2.0
        plot_cy = (projector.y_min + projector.y_max) / 2.0
        px_scale = w / plot_sx

        mask_im = Image.new("L", (w, h), 0)
        mask_draw = ImageDraw.Draw(mask_im)
        for info in self.dev_data.values():
            pts = []
            for c in info["coordinates"]:
                cx2d, cy2d = projector._to_canvas_2d(c[1], c[2])
                px = int(round((cx2d - plot_cx) * px_scale + w / 2.0))
                py = int(round(h / 2.0 - (cy2d - plot_cy) * px_scale))
                pts.append((px, py))
            mask_draw.polygon(pts, fill=255)
        faces_mask = np.array(mask_im) > 0

        # 投影面内の全ピクセルがのりしろ有無で完全一致する
        np.testing.assert_array_equal(
            res_with_tabs[faces_mask],
            res_no_tabs[faces_mask],
            err_msg="星図モードでのりしろが投影面の前面に上書きされています",
        )

        # 投影面の外側にはのりしろ色 (210, 210, 210) が描画されていること
        outside = res_with_tabs[~faces_mask]
        tab_pixels = np.all(outside == np.array([210, 210, 210]), axis=-1)
        self.assertGreater(int(np.sum(tab_pixels)), 500, "星図モードで外側ののりしろが描画されていません")

    def test_legacy_projector_tabs_behind_faces(self):
        """Legacy DymaxionProjector: 同様にのりしろが投影面の背面側に描画されること"""
        plot_sx, plot_sy, cx, cy, w, h = _compute_bounds(self.dev_data, width=400)
        faces_mask = _build_faces_mask(self.dev_data, plot_sx, plot_sy, cx, cy, w, h)

        with tempfile.TemporaryDirectory() as tmpdir:
            base_opts = {
                "projection": "equirectangular",
                "plot_size_x": plot_sx,
                "plot_size_y": plot_sy,
                "dymax_xsize": w,
                "dymax_ysize": h,
                "plot_area_center_x": cx,
                "plot_area_center_y": cy,
                "bg_color": (255, 255, 255),
                "draw_border": False,
            }
            projector = LegacyDymaxionProjector(self.transformations, earth_radius=1.0)
            res_no_tabs = projector.project(
                self.solid_im,
                {**base_opts, "output_image_path": os.path.join(tmpdir, "legacy_no_tabs.png"), "draw_tabs": False},
                development_data=self.dev_data,
            )
            res_with_tabs = projector.project(
                self.solid_im,
                {**base_opts, "output_image_path": os.path.join(tmpdir, "legacy_with_tabs.png"), "draw_tabs": True},
                development_data=self.dev_data,
            )

        np.testing.assert_array_equal(
            res_with_tabs[faces_mask],
            res_no_tabs[faces_mask],
            err_msg="旧プロジェクターでのりしろが投影面の前面に上書きされています",
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
