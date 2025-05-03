'''
vertices,vertices3d,center3dのデータ構造
    vertices = { n:                         # インデックス番号(int64)
        'x': np.float64(x),                 # 頂点のx座標(np.float64)
        'y': np.float64(y),                 # 頂点のy座標(np.float64)
        'z': np.float64(z),                 # 頂点のz座標(np.float64)
        'r': np.float64(r),                 # 3d空間の原点からの距離(np.float64)
        'theta': np.float64(theta),         # 球面座標形式の天頂角Θ(rad)(np.float64)
        'phi': np.float64(phi),             # 球面座標形式の回転角φ(rad)(np.float64)
        'u': np.float64(u),                 # UV座標系のU座標(np.float64)
        'v': np.float64(v)                  # UV座標系のV座標(np.float64)
    }
'''
class Vertices:
    def __init__(self, vertices, faces):
        '''
        クラスのメンバ変数を初期化します。
        値の入るものは、値を入れます。
        '''
        self._index = 0
        self._x = 0.0
        self._y = 0.0
        self._z = 0.0
        self._r = 0.0
        self._theta = 0.0
        self._phi = 0.0
        self._u = 0.0
        self._v = 0.0
        self._coordinates = (self.x, self.y, self.y)
        self._coordinates_s =(self.r, self.theta, self.phi)
        self._coordinates_uv = (self.u, self.v)

    @property
    def index(self):
        """頂点インデックスの番号を返します。"""
        return self._index

    @index.setter
    def index(self, value):
        """頂点インデックスの番号を設定します。"""
        self._index = value
    
    @property
    def x(self):
        """頂点のx座標を返します。"""
        return self._x

    @x.setter
    def x(self, value):
        """頂点のx座標を設定します。"""
        self._x = value
    
    @property
    def y(self):
        """頂点のy座標を返します。"""
        return self._y

    @y.setter
    def y(self, value):
        """頂点のy座標を設定します。"""
        self._y = value
    
    @property
    def z(self):
        """頂点のz座標を返します。"""
        return self._z

    @z.setter
    def z(self, value):
        """頂点のz座標を設定します。"""
        self._z = value
    
    @property
    def r(self):
        """頂点の3dポリゴンの中心からの距離を返します。"""
        return self._r

    @r.setter
    def r(self, value):
        """頂点の3dポリゴンの中心からの距離を設定します。"""
        self._r = value
    
    @property
    def theta(self):
        """頂点の天頂角Θを返します。"""
        return self._theta

    @theta.setter
    def theta(self, value):
        """頂点の天頂角Θを設定します。"""
        self._theta = value
    
    @property
    def phi(self):
        """頂点の方位角φを返します。"""
        return self._phi

    @phi.setter
    def phi(self, value):
        """頂点の方位角φを設定します。"""
        self._phi = value

    @property
    def u(self):
        """UVマップ上のu座標を返します。"""
        return self._u

    @u.setter
    def u(self, value):
        """UVマップ上のu座標を設定します。"""
        self._u = value

    @property
    def v(self):
        """UVマップ上のv座標を返します。"""
        return self._v

    @v.setter
    def v(self, value):
        """UVマップ上のv座標を設定します。"""
        self._v = value

    @property
    def coordinates(self):
        """頂点の座標のリストを返します。"""
        return self._coordinates

    @coordinates.setter
    def coordinates(self, value):
        """頂点の座標のリストを設定します。"""
        self._coordinates = value

    @property
    def coordinates_s(self):
        """頂点の座標（球面座標）のリストを返します。"""
        return self._coordinates_s

    @coordinates_s.setter
    def coordinates_s(self, value):
        """頂点の座標(球面座標)を設定します。"""
        self._coordinates_s = value

    @property
    def coordinates_uv(self):
        """頂点の座標（UV）のリストを返します。"""
        return self._coordinates_uv

    @coordinates_uv.setter
    def coordinates_uv(self, value):
        """頂点の座標(UV)を設定します。"""
        self._coordinates_uv = value
