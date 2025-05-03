'''
    projection_dataの構造
    globe_shape_data['projection_data'][i] = {  # i: 平面のインデックス番号(int64)
            'face_type': '',                    # 平面の種類('pentagon' or 'hexagon')
            'vertices3d': {},                   # 3d立体の座標の辞書(上の記述参照)
            'vertices2d': {},                   # 2d展開図の座標の辞書(上の記述参照)
            'center3d': {},                     # 3d立体の側面の中心座標(上の記述参照)
            'center2d': {},                     # 2d展開図の多角形の中心座標(上の記述参照)
            "plane_equation": [],               # 3d立体の側面の平面方程式の係数リスト
                                                # [np.float64(a), np.float64(b), np.float64(c), np.float64(d)]
            "transformation_matrix": [],        # 3d立体の各頂点を2d展開図の所定の位置に一次変換する回転行列(3x3リスト)
            "translation_vector": [],           # 3d立体の各頂点を2d展開図の所定の位置に一次変換する平行移動ベクトル([np.float64(x), np.float64(y), np.float64(z)])
        }
'''
class ProjectionData:
    def __init__(self, vertices = None, faces = None):
        '''
        クラスのメンバ変数を初期化します。
        値の入るものは、値を入れます。
        '''
        self._face_type = ''
        self._vertices3d = {}
        self._vertices2d = {}
        self._center3d = {}
        self._center2d = {}
        self._plane_equation = []
        self._transformation_matrix = []
        self._translation_vector = []

    @property
    def face_type(self):
        """面の種別を返します。"""
        return self._face_type

    @face_type.setter
    def face_type(self, value):
        """面の種別を設定します。"""
        self._face_type = value

    @property
    def vertices3d(self):
        """3dの頂点座標のクラスを返します。"""
        return self._vertices3d

    @vertices3d.setter
    def vertices3d(self, value):
        """3dの頂点座標のクラスを設定します。"""
        self._vertices3d = value


    @property
    def vertices2d(self):
        """2dの頂点座標のクラスを返します。"""
        return self._vertices2d

    @vertices2d.setter
    def vertices2d(self, value):
        """2dの頂点座標のクラスを設定します。"""
        self._vertices2d = value


    @property
    def center3d(self):
        """3dの中心座標のクラスを返します。"""
        return self._center3d

    @center3d.setter
    def center3d(self, value):
        """3dの中心座標のクラスを設定します。"""
        self._center3d = value

    @property
    def center2d(self):
        """2dの頂点座標のクラスを返します。"""
        return self._center2d

    @center2d.setter
    def center2d(self, value):
        """2dの中心座標のクラスを設定します。"""
        self._center2d = value

    @property
    def plane_equation(self):
        """平面方程式の係数のクラスを返します。"""
        return self._plane_equation

    @plane_equation.setter
    def plane_equation(self, value):
        """平面方程式の係数のクラスを設定します。"""
        self._plane_equation = value

    @property
    def transformation_matrix(self):
        """1次変換の回転行列のクラスを返します。"""
        return self._transformation_matrix

    @transformation_matrix.setter
    def transformation_matrix(self, value):
        """1次変換の回転行列のクラスを設定します。"""
        self._transformation_matrix = value

    @property
    def translation_vector(self):
        """1次変換の平行移動ベクトルのクラスを返します。"""
        return self._translation_vector

    @translation_vector.setter
    def translation_vector(self, value):
        """1次変換の平行移動ベクトルのクラスを設定します。"""
        self._translation_vector = value
