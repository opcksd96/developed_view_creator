import numpy as np

from src import shape_generator
from src.globe_shape_data.globe_shape_data import GlobeShapeData


class GoreShapeData(GlobeShapeData):
    def __init__(self, segments=12):
        # 1. 舟型形状の生成
        vertices, faces = shape_generator.generate_shape('gores', num_gores=segments)
        super().__init__(vertices, faces)
        self.segments = segments
        self.constants['earth_radius'] = 1.0 # 正規化済み
        
        # 2. 面配置（FaceMapper）の初期化
        from src.plane_arranger.face_mapper import FaceMapper
        self.mapper = FaceMapper(self.vertices, self.faces)
        self.transformations = None
        self._development_data = None

    def generate_gores(self, segments=12):
        """
        舟型（Gores）の展開図データを生成します。
        """
        development_data = {}
        num_gores = segments
        
        # self._faces は辞書形式 {index: [v_indices]}
        for f_idx, v_indices in self.faces.items():
            # 頂点座標の取得 (self.vertices[i] は辞書形式)
            face_vertices_coords = []
            for i in v_indices:
                v = self.vertices[i]
                face_vertices_coords.append([v['x'], v['y'], v['z']])
            
            f_center = np.mean(face_vertices_coords, axis=0)
            f_r = np.linalg.norm(f_center)
            f_lat = np.degrees(np.arcsin(np.clip(f_center[2] / f_r, -1.0, 1.0)))
            
            # レイアウト用の中心経度
            gore_width = 360 / num_gores
            gore_center_lon = -180 + (f_idx + 0.5) * gore_width
            
            # 赤道で舟同士を接触させる
            scale_fact = 2.0 / 180.0
            layout_center_x = gore_center_lon
            
            target_coords = []
            for v_idx in v_indices:
                v = self.vertices[v_idx]
                v_r = v['r']
                v_lat = v['v']
                v_lon = v['u']
                
                d_lon = v_lon - gore_center_lon
                if d_lon > 180: d_lon -= 360
                if d_lon < -180: d_lon += 360
                
                vx = (layout_center_x + d_lon * np.cos(np.radians(v_lat))) * scale_fact
                vy = v_lat * scale_fact
                target_coords.append([v_idx, vx, vy])
            
            development_data[f_idx] = {
                'center': [layout_center_x * scale_fact, f_lat * scale_fact],
                'coordinates': target_coords,
                'type': 'gore-segment',
                'layout_center_lon': layout_center_x, 
                'gore_center_lon': gore_center_lon,   
                'scale_fact': scale_fact,
                'half_lon_span': gore_width / 2.0,
            }
        
        # transformations も計算しておく
        self.transformations, self._development_data = self.mapper.calculate_transformations(development_data=development_data)
            
        return self._development_data

    def get_transformations(self):
        return self.transformations
