import numpy as np
from src.shape_generator.transformation_calculation import compute_rotation_matrix, compute_translation_vector

class TransformationService:
    """
    各面の 3D➔2D アフィン変換パラメータ（回転行列・平行移動ベクトル・平面方程式）の算出、
    および極回転オフセットに対応する「ロドリゲス極回転行列（direct_rot_matrix）」の算出を担当するサービス。
    
    プロジェクションパイプラインと幾何行列算出ロジックの密結合を完全に解消します。
    """
    
    @staticmethod
    def calculate_face_transformations(graph, development_data):
        """
        接続グラフおよび2D展開配置情報から、各面のアフィン変換行列、平行移動ベクトル、法線ベクトルを算出します。
        
        Args:
            graph (ConnectionGraph): 幾何接続グラフ
            development_data (dict): 2D展開図配置データ
            
        Returns:
            dict: {face_id: {'rotation_matrix': ..., 'translation_vector': ..., 'plane_equation': ...}}
        """
        transformations = {}
        for face_index, face in graph.faces.items():
            if face_index not in development_data:
                continue
                
            # 1. 3D頂点座標の取得
            source_points = np.array([graph.vertices[v] for v in face])
            
            # 2. 2D展開図頂点座標の取得（Z=0平面として扱う）
            face_coords = development_data[face_index]['coordinates']
            coord_map = {int(c[0]): np.array([c[1], c[2], 0.0]) for c in face_coords}
            try:
                target_points = np.array([coord_map[v] for v in face])
            except KeyError:
                continue
                
            # 3. アフィン変換（回転と平行移動）の計算
            rot_matrix = compute_rotation_matrix(source_points, target_points)
            trans_vector = compute_translation_vector(source_points, target_points, rot_matrix)
            
            # 4. 法線ベクトルと平面方程式の計算 (a*x + b*y + c*z + d = 0)
            normal = np.array(graph.face_normals[face_index])
            center3d = np.mean(source_points, axis=0)
            d = -np.dot(normal, center3d)
            
            transformations[face_index] = {
                'rotation_matrix': rot_matrix.tolist(),
                'translation_vector': trans_vector.tolist(),
                'plane_equation': {
                    'a': float(normal[0]),
                    'b': float(normal[1]),
                    'c': float(normal[2]),
                    'd': float(d)
                }
            }
            
        return transformations

    @staticmethod
    def calculate_rodrigues_rotation(development_data, transformations, offset_lat, offset_lon):
        """
        展開図のバウンディングボックス中心から、指定された緯度経度ターゲット位置への
        ロドリゲス極回転行列 (direct_rot_matrix) を算出します。
        
        Args:
            development_data (dict): 2D展開図配置データ
            transformations (dict): 各面のアフィン変換情報
            offset_lat (float): ターゲット中心緯度 (度数法)
            offset_lon (float): ターゲット中心経度 (度数法)
            
        Returns:
            np.ndarray: 3x3 ロドリゲス回転の転置行列 (direct_rot_matrix)
        """
        if offset_lat == 0.0 and offset_lon == 0.0:
            return np.eye(3)
            
        # 1. 展開図全体のバウンディングボックス中心に対応する3D単位ベクトルを算出
        all_2d = np.array([d['center'] for d in development_data.values()])
        cx = (all_2d[:, 0].min() + all_2d[:, 0].max()) / 2
        cy = (all_2d[:, 1].min() + all_2d[:, 1].max()) / 2
        
        # 中心に最も近い面を探索
        best_f, best_d = None, float('inf')
        for f, d in development_data.items():
            dist = (d['center'][0] - cx)**2 + (d['center'][1] - cy)**2
            if dist < best_d:
                best_d, best_f = dist, f
                
        # 該当する面の変換行列を適用して 2D中心 ➔ 3Dベクトルへ逆変換
        rot = np.array(transformations[best_f]['rotation_matrix'])
        trans = np.array(transformations[best_f]['translation_vector'])
        
        p2d = np.array([cx, cy, 0.0]) - trans
        p3d = p2d @ rot
        p3d[1] *= -1  # 左右の反転を解消 (projector.pyの座標系に合致)
        
        norm = np.linalg.norm(p3d)
        if norm > 1e-10:
            belt_dir = p3d / norm
        else:
            belt_dir = np.array([0.0, -1.0, 0.0]) # デフォルトフォールバック
            
        # 2. ユーザー指定のターゲット緯度経度 ➔ 3Dターゲット単位ベクトル
        t_lat = np.radians(offset_lat)
        t_lon = np.radians(offset_lon)
        target_dir = np.array([
            np.cos(t_lat) * np.cos(t_lon),
            np.cos(t_lat) * np.sin(t_lon),
            np.sin(t_lat)
        ])
        
        # 3. belt_dir から target_dir へのロドリゲス回転行列 M を構築
        v = np.cross(belt_dir, target_dir)
        s = np.linalg.norm(v)
        c = np.dot(belt_dir, target_dir)
        
        if s < 1e-10:
            if c > 0:
                M = np.eye(3)
            else:
                # 180度反転
                M = np.array([[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]], dtype=float)
        else:
            vx = np.array([
                [0.0, -v[2], v[1]],
                [v[2], 0.0, -v[0]],
                [-v[1], v[0], 0.0]
            ])
            M = np.eye(3) + vx + (vx @ vx) * ((1.0 - c) / (s**2))
            
        # projector.py では p_earth = p_layout @ M.T なので、M.T (転置) を返す
        return M.T
