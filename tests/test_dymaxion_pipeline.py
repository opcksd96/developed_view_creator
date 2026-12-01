"""
ダイマクション投影パイプライン テストコード

テスト項目:
  1. 展開図配置 (face_arrangement) の正常動作
  2. 変換行列・平行移動ベクトルの計算 (transformation_calculation)
  3. パイプライン全体: build() → run() で出力画像が保存されること
  4. 各多面体で最低60%以上の面が配置されること
"""
import os
import sys
import unittest
import numpy as np
from PIL import Image

# プロジェクトルートをパスに追加
_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, _ROOT)

from src.shape_generator.geometry_builder import generate_shape_by_type
from src.shape_generator.connection_graph import ConnectionGraph
from src.shape_generator.transformation_calculation import (
    compute_rotation_matrix,
    compute_translation_vector,
)
from src.projection.face_arrangement import (
    arrange_faces_generalized,
    calculate_y_limits_generalized,
)
from src.projection.dymaxion_pipeline import DymaxionPipeline

# テスト用出力ディレクトリ
_OUTPUT_DIR = os.path.join(_ROOT, "output", "test_projection")


def _make_synthetic_equirectangular(width=360, height=180, path=None):
    """
    テスト用の正距円筒図法 (equirectangular) 画像を生成します。
    緯度・経度のグラデーションパターンです。
    """
    arr = np.zeros((height, width, 3), dtype=np.uint8)
    for j in range(height):
        for i in range(width):
            arr[j, i, 0] = int(i / width * 255)      # R: 経度方向
            arr[j, i, 1] = int(j / height * 255)     # G: 緯度方向
            arr[j, i, 2] = 128                         # B: 固定
    im = Image.fromarray(arr)
    if path:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        im.save(path)
    return im


class TestFaceArrangement(unittest.TestCase):
    """展開図2D配置のテスト"""

    def _run_arrangement(self, shape_type):
        vertices, faces = generate_shape_by_type(shape_type)
        graph = ConnectionGraph(vertices, faces)
        avg_r = np.mean([
            np.linalg.norm(np.mean([vertices[v] for v in face], axis=0))
            for face in faces
        ])
        y_limits = calculate_y_limits_generalized(avg_r)
        dev_data = arrange_faces_generalized(graph, y_limits=y_limits)
        return dev_data, len(faces)

    def test_tetrahedron_arrangement(self):
        dev_data, total = self._run_arrangement('tetrahedron')
        self.assertEqual(len(dev_data), total, "正四面体: 全面が配置されるべき")

    def test_cube_arrangement(self):
        dev_data, total = self._run_arrangement('cube')
        self.assertEqual(len(dev_data), total, "正六面体: 全面が配置されるべき")

    def test_octahedron_arrangement(self):
        dev_data, total = self._run_arrangement('octahedron')
        self.assertEqual(len(dev_data), total, "正八面体: 全面が配置されるべき")

    def test_icosahedron_arrangement(self):
        dev_data, total = self._run_arrangement('icosahedron')
        ratio = len(dev_data) / total
        self.assertGreaterEqual(ratio, 0.6, f"正二十面体: 60%以上配置されるべき (got {ratio:.0%})")

    def test_truncated_icosahedron_arrangement(self):
        dev_data, total = self._run_arrangement('truncated_icosahedron')
        ratio = len(dev_data) / total
        self.assertGreaterEqual(ratio, 0.6, f"切頂二十面体: 60%以上配置されるべき (got {ratio:.0%})")

    def test_coordinates_are_finite(self):
        """全座標が有限値 (NaN/Inf なし) であることを確認"""
        vertices, faces = generate_shape_by_type('octahedron')
        graph = ConnectionGraph(vertices, faces)
        avg_r = np.mean([np.linalg.norm(np.mean([vertices[v] for v in f], axis=0)) for f in faces])
        dev_data = arrange_faces_generalized(graph, y_limits=calculate_y_limits_generalized(avg_r))

        for face_id, face_info in dev_data.items():
            for coord in face_info['coordinates']:
                self.assertTrue(
                    np.all(np.isfinite(coord[1:])),
                    f"Face {face_id} に非有限座標が含まれています: {coord}"
                )


class TestTransformationMatrices(unittest.TestCase):
    """変換行列・平行移動ベクトル算出のテスト"""

    def test_rotation_is_orthogonal(self):
        """回転行列が直交行列 (R^T R = I) であることを確認"""
        vertices, faces = generate_shape_by_type('tetrahedron')
        graph = ConnectionGraph(vertices, faces)
        dev_data = arrange_faces_generalized(graph, y_limits=(-5, 5))

        for face_index, face in enumerate(faces):
            if face_index not in dev_data:
                continue
            source_points = np.array([vertices[v] for v in face])
            face_coords = dev_data[face_index]['coordinates']
            coord_map = {int(c[0]): np.array([c[1], c[2], 0.0]) for c in face_coords}
            try:
                target_points = np.array([coord_map[v] for v in face])
            except KeyError:
                continue

            R = compute_rotation_matrix(source_points, target_points)
            np.testing.assert_almost_equal(
                R.T @ R, np.eye(3), decimal=5,
                err_msg=f"Face {face_index}: 回転行列が直交行列でありません"
            )

    def test_rotation_det_is_one(self):
        """回転行列の行列式が +1 (反射なし) であることを確認"""
        vertices, faces = generate_shape_by_type('cube')
        graph = ConnectionGraph(vertices, faces)
        dev_data = arrange_faces_generalized(graph, y_limits=(-5, 5))

        for face_index, face in enumerate(faces):
            if face_index not in dev_data:
                continue
            source_points = np.array([vertices[v] for v in face])
            face_coords = dev_data[face_index]['coordinates']
            coord_map = {int(c[0]): np.array([c[1], c[2], 0.0]) for c in face_coords}
            try:
                target_points = np.array([coord_map[v] for v in face])
            except KeyError:
                continue

            R = compute_rotation_matrix(source_points, target_points)
            det = np.linalg.det(R)
            self.assertAlmostEqual(det, 1.0, places=5, msg=f"Face {face_index}: det(R) = {det:.6f} (期待値: 1.0)")

    def test_translation_brings_centers_close(self):
        """変換適用後、3D面の中心が2D面の中心に近づくことを確認"""
        vertices, faces = generate_shape_by_type('octahedron')
        graph = ConnectionGraph(vertices, faces)
        dev_data = arrange_faces_generalized(graph, y_limits=(-5, 5))

        for face_index, face in enumerate(faces):
            if face_index not in dev_data:
                continue
            source_points = np.array([vertices[v] for v in face])
            face_coords = dev_data[face_index]['coordinates']
            coord_map = {int(c[0]): np.array([c[1], c[2], 0.0]) for c in face_coords}
            try:
                target_points = np.array([coord_map[v] for v in face])
            except KeyError:
                continue

            R = compute_rotation_matrix(source_points, target_points)
            t = compute_translation_vector(source_points, target_points, R)

            # 変換後の重心
            rotated = source_points @ R.T + t
            center_transformed = np.mean(rotated, axis=0)
            center_target = np.mean(target_points, axis=0)

            np.testing.assert_almost_equal(
                center_transformed, center_target, decimal=4,
                err_msg=f"Face {face_index}: 変換後の重心が一致しません"
            )


class TestDymaxionPipelineOutput(unittest.TestCase):
    """パイプライン全体の統合テスト"""

    @classmethod
    def setUpClass(cls):
        """テスト用の合成入力画像を生成"""
        os.makedirs(_OUTPUT_DIR, exist_ok=True)
        cls.input_path = os.path.join(_OUTPUT_DIR, "_test_input_equirect.png")
        _make_synthetic_equirectangular(360, 180, cls.input_path)

    def _run_pipeline(self, shape_type, output_size=400):
        output_path = os.path.join(_OUTPUT_DIR, f"proj_{shape_type}.png")
        pipeline = DymaxionPipeline(shape_type=shape_type)
        pipeline.build()
        result = pipeline.run(
            self.input_path,
            output_path,
            projection='equirectangular',
            output_size=output_size,
            draw_border=True,
        )
        return result, output_path, pipeline

    def test_tetrahedron_output_saved(self):
        result, path, _ = self._run_pipeline('tetrahedron')
        self.assertTrue(os.path.exists(path), "tetrahedron の出力ファイルが保存されていません")
        self.assertGreater(result.size, 0)

    def test_cube_output_saved(self):
        result, path, _ = self._run_pipeline('cube')
        self.assertTrue(os.path.exists(path), "cube の出力ファイルが保存されていません")
        self.assertGreater(result.size, 0)

    def test_octahedron_output_saved(self):
        result, path, _ = self._run_pipeline('octahedron')
        self.assertTrue(os.path.exists(path), "octahedron の出力ファイルが保存されていません")
        self.assertGreater(result.size, 0)

    def test_icosahedron_output_saved(self):
        result, path, _ = self._run_pipeline('icosahedron')
        self.assertTrue(os.path.exists(path))
        self.assertGreater(result.size, 0)

    def test_truncated_icosahedron_output_saved(self):
        result, path, _ = self._run_pipeline('truncated_icosahedron', output_size=600)
        self.assertTrue(os.path.exists(path))
        self.assertGreater(result.size, 0)

    def test_output_not_all_background(self):
        """出力画像が全背景色（投影失敗）でないことを確認"""
        result, _, pipeline = self._run_pipeline('octahedron')
        bg = np.array([255, 255, 255])
        # 背景色と異なるピクセルが存在するか
        non_bg = np.any(result != bg, axis=-1)
        ratio = np.sum(non_bg) / non_bg.size
        self.assertGreater(ratio, 0.01, f"投影ピクセルが全体の1%未満です (ratio={ratio:.2%})")

    def test_transformations_cover_most_faces(self):
        """build() 後に変換行列が大部分の面をカバーしていることを確認"""
        pipeline = DymaxionPipeline(shape_type='cube')
        pipeline.build()
        ratio = len(pipeline.transformations) / len(pipeline.faces)
        self.assertGreaterEqual(ratio, 0.8, f"cube: 変換行列が80%以上の面をカバーすべき (got {ratio:.0%})")

    def test_real_world_image(self):
        """実際の入力画像で投影が完了することを確認（存在する場合のみ）"""
        real_input = os.path.join(
            _ROOT, "input",
            "publicdomainq-0021614hdq.jpg.pagespeed.ce.9U8YWjFlYY.jpg"
        )
        if not os.path.exists(real_input):
            self.skipTest("実画像ファイルが存在しないためスキップします")

        output_path = os.path.join(_OUTPUT_DIR, "proj_real_truncated_icosahedron.png")
        pipeline = DymaxionPipeline(shape_type='truncated_icosahedron')
        result = pipeline.run(real_input, output_path, output_size=800, draw_border=True)

        self.assertTrue(os.path.exists(output_path))
        non_bg = np.any(result != np.array([255, 255, 255]), axis=-1)
        self.assertGreater(np.sum(non_bg) / non_bg.size, 0.01)


if __name__ == '__main__':
    unittest.main(verbosity=2)
