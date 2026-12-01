import numpy as np

from .connection_graph import ConnectionGraph
from .face_arrangement import arrange_faces_generalized, calculate_y_limits_generalized
from .transformation_calculation import compute_rotation_matrix, compute_translation_vector


class FaceMapper:
    """
    Part 2: 3Dモデルの各面を2D展開図に投影するための変換行列と変換ベクトルを計算するクラス。
    """
    def __init__(self, vertices, faces):
        # GlobeShapeData から渡される場合、vertices は辞書 (key: index, value: dict) の可能性があるため抽出する
        if isinstance(vertices, dict) and len(vertices) > 0 and isinstance(list(vertices.values())[0], dict):
            self.vertices = np.array([[v['x'], v['y'], v['z']] for v in vertices.values()])
        elif isinstance(vertices, list) and len(vertices) > 0 and isinstance(vertices[0], dict):
            self.vertices = np.array([[v['x'], v['y'], v['z']] for v in vertices])
        else:
            self.vertices = np.array(vertices)
            
        if isinstance(faces, dict):
            self.faces = faces
        else:
            self.faces = {i: list(face) for i, face in enumerate(faces)}
        self.face_count = len(self.faces)
        
        # 1. 接続グラフの構築
        self.graph = ConnectionGraph(self.vertices, self.faces)
        
        # モデルの基本半径 (外接球半径)
        self.earth_radius = np.linalg.norm(self.vertices[0])
        
        # 2. 面の種類（頂点数）ごとに半径データをキャッシュ
        self.radii_map = {}
        for face_index, face_indices in self.faces.items():
            n = len(face_indices)
            if n not in self.radii_map:
                self.radii_map[n] = {
                    'face_radius': self._calculate_face_radius(face_indices),
                    'inner_radius': self._calculate_inner_radius(face_indices)
                }

    def _calculate_face_radius(self, face_indices):
        center = np.mean([self.vertices[i] for i in face_indices], axis=0)
        return np.linalg.norm(self.vertices[face_indices[0]] - center)

    def _calculate_inner_radius(self, face_indices):
        center = np.mean([self.vertices[i] for i in face_indices], axis=0)
        v0 = self.vertices[face_indices[0]]
        v1 = self.vertices[face_indices[1]]
        edge_mid = (v0 + v1) / 2
        return np.linalg.norm(edge_mid - center)

    def calculate_transformations(self, method='random_walk', development_data=None, papercraft=False):
        """
        2D配置を決定し、各面の変換行列と変換ベクトルを計算します。
        """
        # 1. 2D展開（アンフォールディング）の実行 (development_dataが提供されていない場合)
        if development_data is None:
            # 平均的な面半径を取得してY制限を計算
            avg_r = np.mean([v['face_radius'] for v in self.radii_map.values()])
            y_limits = calculate_y_limits_generalized(avg_r)

            # ペーパークラフト制約（先輩仕様）は、切頂二十面体（面の種類が2つ以上）にのみ適用する
            if len(self.radii_map) == 1:
                papercraft = False
                
            # Y上限 = 6角形同士の中心間距離 = inner_6 × 2（画像y軸は下向き正なので、数学y正方向は「上」方向 = 制限側）
            # X制限 = 6角形中心間距離 × cos(30°) × 2.5
            # ペーパークラフト時は、複数回試行して最も多くの面を配置できたものを採用する
            best_dev = None
            max_faces = -1
            num_trials = 20 if papercraft else 1
            for trial in range(num_trials):
                # 内接半径の辞書を作成 {角数: 半径}
                inner_radii = {n: v['inner_radius'] for n, v in self.radii_map.items()}
                
                dev = arrange_faces_generalized(
                    self.graph,
                    method=method,
                    y_limits=y_limits,
                    papercraft=papercraft,
                    inner_radii=inner_radii
                )
                if len(dev) > max_faces:
                    max_faces = len(dev)
                    best_dev = dev
                if max_faces == self.graph.face_count:
                    break # 全面配置できたら終了
            
            development_data = best_dev

        # 2. 各面の変換行列・ベクトル・平面方程式を計算
        transformations = {}
        for face_index in range(self.face_count):
            if face_index not in development_data:
                continue # 配置されなかった面はスキップ
                
            # 3D頂点
            source_points = np.array([self.vertices[i] for i in self.faces[face_index]])
            
            # 2D頂点 (development_dataから取得して順序を合わせる)
            face_indices = self.faces[face_index]
            target_coords = development_data[face_index]['coordinates']
            coord_map = {int(c[0]): [c[1], c[2], 0.0] for c in target_coords}
            target_points = np.array([coord_map[idx] for idx in face_indices])
            
            # Kabschアルゴリズムによる回転・平行移動の計算
            rot_matrix = compute_rotation_matrix(source_points, target_points)
            trans_vector = compute_translation_vector(source_points, target_points, rot_matrix)
            
            # 3D平面の方程式 (法線ベクトルと距離d)
            normal = self.graph.face_normals[face_index]
            center3d = np.mean(source_points, axis=0)
            d = -np.dot(normal, center3d)
            
            transformations[face_index] = {
                'rotation_matrix': rot_matrix,
                'translation_vector': trans_vector,
                'plane_equation': {'a': normal[0], 'b': normal[1], 'c': normal[2], 'd': d},
                'center2d': development_data[face_index]['center'],
                'face_type': f"{len(face_indices)}-gon"
            }
            
        return transformations, development_data
