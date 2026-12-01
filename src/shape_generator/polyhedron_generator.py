from src import shape_generator
from src.globe_shape_data.globe_shape_data import GlobeShapeData
from src.plane_arranger.face_mapper import FaceMapper


class PolyhedronShapeData(GlobeShapeData):
    def __init__(self, shape_type='truncated_icosahedron'):
        # 1. 形状の生成
        vertices, faces = shape_generator.generate_shape(shape_type)
        super().__init__(vertices, faces)
        
        # 2. 面配置（FaceMapper）の初期化
        self.mapper = FaceMapper(self.vertices, self.faces)
        self.transformations = None
        self._development_data = None

    def calculate_development_data(self, method='random_walk', papercraft=False):
        """
        Dymaxion（または他の多面体）の展開図データを計算します。
        """
        self.transformations, self._development_data = self.mapper.calculate_transformations(method=method, papercraft=papercraft)
        
        # 定数データの同期
        self.constants.update({
            'earth_radius': self.mapper.earth_radius,
            'radii_map': self.mapper.radii_map
        })
        
        return self._development_data

    def get_transformations(self):
        return self.transformations
