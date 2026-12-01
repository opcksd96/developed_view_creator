"""
ダイマクション投影パイプライン統合クラス

使用方法:
    pipeline = DymaxionPipeline(shape_type='truncated_icosahedron')
    pipeline.run(input_image_path, output_image_path)
"""
import os
import sys
import numpy as np
from PIL import Image

# パス解決
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(_HERE, "../..")))

from src.shape_generator.geometry_builder import generate_shape_by_type
from src.shape_generator.connection_graph import ConnectionGraph
from src.shape_generator.transformation_calculation import (
    compute_rotation_matrix,
    compute_translation_vector,
)
from src.projection.face_arrangement import arrange_faces_generalized, calculate_y_limits_generalized
from src.projection.projector import DymaxionProjector


class DymaxionPipeline:
    """
    入力画像 → 多面体展開図への投影パイプライン。

    Steps:
      1. 多面体ジオメトリ生成 (geometry_builder)
      2. 接続グラフ構築 (connection_graph)
      3. 展開図2D配置 (face_arrangement)
      4. 各面の変換行列・平行移動ベクトル算出 (transformation_calculation)
      5. バックワード投影 (projector)
    """

    def __init__(self, shape_type='truncated_icosahedron'):
        """
        Args:
            shape_type (str): 投影先の多面体種別
                'tetrahedron' | 'cube' | 'octahedron' |
                'dodecahedron' | 'icosahedron' | 'truncated_icosahedron'
        """
        self.shape_type = shape_type
        self.vertices = None
        self.faces = None
        self.graph = None
        self.development_data = None
        self.transformations = None
        self._built = False

    def build(self):
        """
        ジオメトリ生成 → 展開図配置 → 変換行列算出 を実行します。
        runを呼ぶ前に明示的に呼び出すことも可能です。
        """
        print(f"[Step 1] Generating geometry: {self.shape_type}")
        self.vertices, self.faces = generate_shape_by_type(self.shape_type)

        print("[Step 2] Building connection graph")
        self.graph = ConnectionGraph(self.vertices, self.faces)

        print("[Step 3] Arranging faces (2D unfolding)")
        avg_r = np.mean([
            np.linalg.norm(np.mean([self.vertices[v] for v in face], axis=0))
            for face in self.faces
        ])
        y_limits = calculate_y_limits_generalized(avg_r)
        
        inner_radii = {}
        for face in self.faces:
            n = len(face)
            if n not in inner_radii:
                pts = [self.vertices[v] for v in face]
                center = np.mean(pts, axis=0)
                face_radius = np.linalg.norm(pts[0] - center)
                inner_radii[n] = face_radius * np.cos(np.pi / n)
                
        papercraft = (self.shape_type == 'truncated_icosahedron')
        
        self.development_data = arrange_faces_generalized(
            self.graph,
            method='random_walk',
            y_limits=y_limits,
            papercraft=papercraft,
            inner_radii=inner_radii
        )

        print("[Step 4] Computing transformation matrices")
        self.transformations = {}
        for face_index, face in enumerate(self.faces):
            if face_index not in self.development_data:
                continue

            # 3D頂点
            source_points = np.array([self.vertices[v] for v in face])

            # 2D展開図の頂点 (Z=0平面として扱う)
            face_coords = self.development_data[face_index]['coordinates']
            coord_map = {int(c[0]): np.array([c[1], c[2], 0.0]) for c in face_coords}
            try:
                target_points = np.array([coord_map[v] for v in face])
            except KeyError:
                continue

            rot_matrix = compute_rotation_matrix(source_points, target_points)
            trans_vector = compute_translation_vector(source_points, target_points, rot_matrix)

            # 法線ベクトルと平面方程式
            normal = np.array(self.graph.face_normals[face_index])
            center3d = np.mean(source_points, axis=0)
            d = -np.dot(normal, center3d)

            self.transformations[face_index] = {
                'rotation_matrix': rot_matrix.tolist(),
                'translation_vector': trans_vector.tolist(),
                'plane_equation': {
                    'a': float(normal[0]),
                    'b': float(normal[1]),
                    'c': float(normal[2]),
                    'd': float(d)
                }
            }

        print(f"  -> {len(self.transformations)}/{len(self.faces)} faces computed.")
        self._built = True

    def run(self, input_image_path, output_image_path,
            projection='equirectangular',
            output_size=2000,
            draw_border=True,
            draw_tabs=False,
            bg_color=(255, 255, 255)):
        """
        投影を実行して画像を保存します。

        Args:
            input_image_path (str): 入力画像パス (equirectangular or mercator)
            output_image_path (str): 出力画像保存先パス
            projection (str): 入力画像の図法 'equirectangular' | 'mercator'
            output_size (int): 出力画像の一辺ピクセル数
            draw_border (bool): 切り取り線を描画するか
            draw_tabs (bool): のりしろを描画するか
            bg_color (tuple): 背景色 (R, G, B)

        Returns:
            np.ndarray: 出力画像の配列
        """
        if not self._built:
            self.build()

        print(f"[Step 5] Projecting image: {input_image_path}")
        im = Image.open(input_image_path).convert('RGB')

        # 展開図の2D座標範囲を計算
        x_min, x_max = float('inf'), float('-inf')
        y_min, y_max = float('inf'), float('-inf')
        for face_info in self.development_data.values():
            for c in face_info['coordinates']:
                x_min = min(x_min, c[1])
                x_max = max(x_max, c[1])
                y_min = min(y_min, c[2])
                y_max = max(y_max, c[2])

        zoom = 1.1
        plot_size_x = (x_max - x_min) * zoom
        plot_size_y = (y_max - y_min) * zoom
        plot_cx = (x_min + x_max) / 2
        plot_cy = (y_min + y_max) / 2

        aspect = plot_size_x / plot_size_y if plot_size_y > 0 else 1.0
        dymax_xsize = output_size
        dymax_ysize = int(output_size / aspect)

        options = {
            'output_image_path': output_image_path,
            'projection': projection,
            'plot_size_x': plot_size_x,
            'plot_size_y': plot_size_y,
            'dymax_xsize': dymax_xsize,
            'dymax_ysize': dymax_ysize,
            'plot_area_center_x': plot_cx,
            'plot_area_center_y': plot_cy,
            'bg_color': bg_color,
            'draw_border': draw_border,
            'draw_tabs': draw_tabs,
        }

        earth_radius = float(np.linalg.norm(self.vertices[0]))
        projector = DymaxionProjector(self.transformations, earth_radius=earth_radius)
        result = projector.project(im, options, development_data=self.development_data)

        return result
