'''
    globe_shape_dataのデータ構造
    globe_shape_data = {
        'vertices': {},                     # 頂点の座標データ * 60
        'faces': {},                        # 多角形の配列データ * 32
        'projection_data': {},              # プロジェクションデータ * 32
        'adjacency_data': {},               # 隣接データ * 32
        'constants': {}                     # 計算用定数 * 5
    }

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

    vertices2d,center2dのデータ構造
    vertices2d = { n:                       # インデックス番号(int64)
        'x': np.float64(x),                 # 頂点のx座標(np.float64)
        'y': np.float64(y),                 # 頂点のy座標(np.float64)
        'z': np.float64(z),                 # 頂点のz座標(np.float64)(常に0.0)
        'r': np.float64(r),                 # 立体の面の中心座標からの距離(np.float64)
        'theta': np.float64(theta),         # 極座標形式の回転角Θ(rad)(np.float64)
    }

    facesのデータ構造
    faces = [P0, P1, P2, P3, P4, (P5)]      # リスト形式(P1,P2,... = int64)
    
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

    adjacency_dataのデータ構造
    adjacency_data = {
        0: [L1, L2, L3, L4, (L5)],               # 各平面の隣接平面のリスト(int64)
        1: ...
        }
    constantsのデータ構造
    constants = {
        "earth_radius": np.float64()            # 地球(儀)（3d立体の外接仮想球面）の半径
        "inner_radius_pentagon": np.float64()   # 正五角形の面の中心から辺までの距離（旧: distance_side5)
        "inner_radius_hexagon":  np.float64()   # 正六角形の面の中心から辺までの距離（旧: distance_side6)
        "outer_radius_pentagon": np.float64()   # 正五角形の面の中心から頂点までの距離(旧: face_)
        "outer_radius_hexagon":  np.float64()   # 正六角形の面の中心から頂点までの距離(旧: face_)
        }
    
    TODO: 実装が必要な関数
        各頂点のgetter, setter(2d,3d)
        各平面リストのgetter, setter
        各平面の中心座標のgetter, setter(2d, 3d)
        各平面の平面方程式の係数のgetter, setter(3d)
        各平面の1次変換の回転行列のgetter, setter
        各平面の1次変換の平行移動ベクトルのgetter, setter
        各平面の隣接平面リストのgetter, setter
        展開図面の座標計算用定数のgetter, setter
        
        設定精度以下の数値を0.0にキャストする関数
        各座標表示形式に変換する変換関数（直交座標, 球面座標, 極座標, UV座標）
        各側面の中心座標を求める関数(2d, 3d)
        各平面の平面方程式の係数を求める関数
        各平面の1次変換の回転行列を求める関数
        各平面の1次変換の平行移動ベクトルを求める関数
        
        ―デバッグ用―
        各数値が正しい数値になってるか、リスト表示する関数
        各点、辺、面をリスト形式で表示する関数
        各面の形状を2d、3dでプロットする関数
        全体の状態を確認するために、すべての点群を2d、3dでプロットする関数
        数値比較用の判定関数
        データをpandasのDataFrame形式のキャストする関数
        データをpickle形式で、保存する関数
        pickle形式のデータを、読み込む関数
'''
import numpy as np


class GlobeShapeData:
    def __init__(self, vertices=None, faces=None):
        """
        初期化メソッド。頂点座標、面の情報を設定します。
        それ以外の情報は、空の配列で初期化します。
        """
        self._vertices = self.register_vertices_data(vertices) or [] # 頂点座標
        self._faces = self.register_faces_data(faces) or {}       # 面の情報
        self._projection_data = self.initialize_projection_data(self.vertices, self.faces)      # 3次元立体と、2次元展開図の諸情報   
        self._adjacency_data = {}       # 隣接データ * 32
        self._constants = self.calculate_face_constants(self.projection_data)            # 計算用定数 * 5
        self._image_array = None
        self._parallels = None
        self._meridians = None

    @property
    def vertices(self):
        """頂点座標を返します。"""
        return self._vertices

    @vertices.setter
    def vertices(self, value):
        """頂点座標を設定します。"""
        self._vertices = value

    @property
    def faces(self):
        """側面リストを返します。"""
        return self._faces

    @faces.setter
    def faces(self, value):
        """側面リストを設定します。"""
        self._faces = value

    @property
    def projection_data(self):
        """プロジェクションデータを返します。"""
        return self._projection_data

    @projection_data.setter
    def projection_data(self, value):
        """プロジェクションデータを設定します。"""
        self._projection_data = value

    @property
    def adjacency_data(self):
        """頂点座標を返します。"""
        return self._adjacency_data

    @adjacency_data.setter
    def adjacency_data(self, value):
        """頂点座標を設定します。"""
        self._adjacency_data = value

    @property
    def constants(self):
        """側面リストを返します。"""
        return self._constants

    @constants.setter
    def constants(self, value):
        """側面リストを設定します。"""
        self._constants = value

    @property
    def image_array(self):
        return self._image_array
    
    @image_array.setter
    def image_array(self, value):
        self._image_array = value

    @property
    def parallels(self):
        return self._parallels

    @parallels.setter
    def parallels(self, value):
        self._parallels = value

    @property
    def meridians(self):
        return self._meridians

    @meridians.setter
    def meridians(self, value):
        self._meridians = value

    def register_vertices_data(self, vertices):
        """頂点座標データを登録する関数"""
        vertices_data = {}
        for i, vertex in enumerate(vertices):
            x, y, z = vertex
            r, theta, phi, u, v = self.cartesian_to_spherical(x, y, z)
            vertices_data[i] = {
                'x': self.set_near_zero_to_zero(x),
                'y': self.set_near_zero_to_zero(y),
                'z': self.set_near_zero_to_zero(z),
                'r': self.set_near_zero_to_zero(r),
                'theta': self.set_near_zero_to_zero(theta),
                'phi': self.set_near_zero_to_zero(phi),
                'u': self.set_near_zero_to_zero(u),
                'v': self.set_near_zero_to_zero(v)
            }
        return vertices_data

    def register_faces_data(self, faces):
        """faces データを登録する関数"""
        faces_data = {}
        if isinstance(faces, dict):
            for face_index, vertices in faces.items():
                faces_data[face_index] = vertices
        else:
            for face_index in range(len(faces)):
                faces_data[face_index] = faces[face_index]
        return faces_data

    def initialize_projection_data(self, vertices, faces):
        """projection_data を初期化する関数"""
        face_types = self.register_face_types(faces)
        vertices3d_dict = self.register_face_vertices(vertices, faces)
        center3d_dict = self.calculate_center3d(vertices3d_dict)
        plane_equation_dict = self.calculate_plane_equation(vertices3d_dict, center3d_dict)
        projection_data = {}
        for i in range(len(faces)):
            projection_data[i] = {
                'face_type': face_types[i],
                'vertices3d': vertices3d_dict[i],
                'vertices2d': {},
                'center3d': center3d_dict[i],
                'center2d': {},
                "plane_equation": plane_equation_dict[i],
                "transformation_matrix": [],
                "translation_vector": [],
            }
        return projection_data

    def register_face_types(self, faces):
        """各面の形状を登録する関数"""
        face_types = {}
        for face_index, vertices in faces.items():
            n = len(vertices)
            if n == 5: face_types[face_index] = 'pentagon'
            elif n == 6: face_types[face_index] = 'hexagon'
            else: face_types[face_index] = f'{n}-gon'
        return face_types

    def register_face_vertices(self, vertices, faces):
        """面の頂点座標を登録する関数"""
        vertices3d = {}
        for face_index, vertices_indices in faces.items():
            vertices3d[face_index] = {}
            for vertex_index in vertices_indices:
                vertices3d[face_index][vertex_index] = vertices[vertex_index]
        return vertices3d

    def calculate_center3d(self, vertices3d_data):
        """center3d を計算する関数"""
        center3d = {}
        for face_index, face_vertices in vertices3d_data.items():
            vertices_coords = []
            for v_data in face_vertices.values():
                vertices_coords.append([v_data['x'], v_data['y'], v_data['z']])
            
            center_coords = np.mean(vertices_coords, axis=0)
            x, y, z = center_coords
            r, theta, phi, u, v = self.cartesian_to_spherical(x, y, z)
            center3d[face_index] = {
                'x': self.set_near_zero_to_zero(x),
                'y': self.set_near_zero_to_zero(y),
                'z': self.set_near_zero_to_zero(z),
                'r': self.set_near_zero_to_zero(r),
                'theta': self.set_near_zero_to_zero(theta),
                'phi': self.set_near_zero_to_zero(phi),
                'u': self.set_near_zero_to_zero(u),
                'v': self.set_near_zero_to_zero(v)
            }
        return center3d

    def calculate_plane_equation(self, vertices3d_dict, center3d_dict):
        """各面の平面方程式を計算する関数"""
        plane_equations = {}
        for face_index in vertices3d_dict.keys():
            # 頂点座標を取得 (最初の3点を使用)
            indices = list(vertices3d_dict[face_index].keys())
            v0 = vertices3d_dict[face_index][indices[0]]
            v1 = vertices3d_dict[face_index][indices[1]]
            v2 = vertices3d_dict[face_index][indices[2]]
            
            p0 = np.array([v0['x'], v0['y'], v0['z']])
            p1 = np.array([v1['x'], v1['y'], v1['z']])
            p2 = np.array([v2['x'], v2['y'], v2['z']])
            
            # ベクトル生成
            vec1 = p1 - p0
            vec2 = p2 - p0
            
            # 法線ベクトル (外積)
            normal = np.cross(vec1, vec2)
            normal = normal / np.linalg.norm(normal)
            
            # 平面の方程式 ax + by + cz + d = 0
            # d = -(ax + by + cz)
            center = center3d_dict[face_index]
            center_vec = np.array([center['x'], center['y'], center['z']])

            # 法線ベクトルが外側を向くように調整
            if np.dot(normal, center_vec) < 0:
                normal = -normal

            a, b, c = normal
            d = -np.dot(normal, center_vec)
            
            plane_equations[face_index] = {
                'a': self.set_near_zero_to_zero(a),
                'b': self.set_near_zero_to_zero(b),
                'c': self.set_near_zero_to_zero(c),
                'd': self.set_near_zero_to_zero(d)
            }
        return plane_equations

    def create_adjacency_data(self):
        """
        adjacency_data を作成する関数 (積集合を用いた方法、探索の順番を維持、修正版)
        指定された頂点ペアの順番で隣接面を探索
        すべての面を探索対象とする
        """
        adjacency_data = {}
        for face_index1, indices1 in self.faces.items():
            adjacency_data[face_index1] = []

            # 頂点ペアの順番で隣接面を探索
            for i in range(len(indices1)):
                v1 = indices1[i]
                v2 = indices1[(i + 1) % len(indices1)]  # 次の頂点
                edge_set = {v1, v2}

                # 他のすべての面を調べる
                for face_index2, indices2 in self.faces.items():
                    if face_index1 != face_index2:
                        indices2_set = set(indices2)
                        if edge_set.issubset(indices2_set):
                            adjacency_data[face_index1].append(face_index2)
                            break
        self.adjacency_data = adjacency_data
        return adjacency_data

    def calculate_face_constants(self, projection_data):
        """
        地球の半径と、各多角形の面の中心から頂点/辺までの距離を計算する汎用関数
        """
        unique_ns = sorted(list(set(len(f) for f in self.faces.values())))
        radii_map = {}
        earth_radius = 0.0

        for n in unique_ns:
            # その頂点数を持つ最初の面を探す
            face_idx = next(i for i, f in self.faces.items() if len(f) == n)
            v_dict = projection_data[face_idx]['vertices3d']
            c_dict = projection_data[face_idx]['center3d']
            
            keys = list(v_dict.keys())
            v0 = np.array([v_dict[keys[0]]['x'], v_dict[keys[0]]['y'], v_dict[keys[0]]['z']])
            v1 = np.array([v_dict[keys[1]]['x'], v_dict[keys[1]]['y'], v_dict[keys[1]]['z']])
            center = np.array([c_dict['x'], c_dict['y'], c_dict['z']])
            
            outer = np.linalg.norm(v0 - center)
            inner = np.linalg.norm((v0 + v1)/2.0 - center)
            radii_map[n] = {'inner': inner, 'outer': outer}
            
            # 地球半径は最大の頂点距離とする
            earth_radius = max(earth_radius, np.linalg.norm(v0))

        constants = {
            "earth_radius": self.set_near_zero_to_zero(earth_radius),
            "radii_map": radii_map
        }
        
        # 旧互換性のためのフォールバック
        if 5 in radii_map:
            constants["inner_radius_pentagon"] = self.set_near_zero_to_zero(radii_map[5]['inner'])
            constants["outer_radius_pentagon"] = self.set_near_zero_to_zero(radii_map[5]['outer'])
        if 6 in radii_map:
            constants["inner_radius_hexagon"] = self.set_near_zero_to_zero(radii_map[6]['inner'])
            constants["outer_radius_hexagon"] = self.set_near_zero_to_zero(radii_map[6]['outer'])
        
        # 5や6がない場合、最初の値をデフォルトとする（エラー回避）
        first_n = unique_ns[0]
        constants.setdefault("inner_radius_pentagon", radii_map[first_n]['inner'])
        constants.setdefault("outer_radius_pentagon", radii_map[first_n]['outer'])
        constants.setdefault("inner_radius_hexagon", radii_map[first_n]['inner'])
        constants.setdefault("outer_radius_hexagon", radii_map[first_n]['outer'])

        return constants

    def set_near_zero_to_zero(self, num, threshold=1e-10):
        """
        数値を受け取り、e-10オーダー以下であれば0.0を返す関数

        Args:
            num (int, float, np.int64, np.float64): 数値
            threshold (float, optional): 閾値. Defaults to 1e-10.

        Returns:
            int or float: 変換後の数値
        """

        if isinstance(num, (int, float, np.int64, np.float64)): # type: ignore
            if abs(num) <= threshold:  # 絶対値が閾値以下であれば
                return 0.0 if isinstance(num, (float, np.float64)) else 0  # type: ignore # 元の型に応じて0.0または0を返す
            else:
                return num  # 閾値以上であればそのまま返す
        else:
            raise TypeError(f"Unexpected type: {type(num)}")  # 予期しない型の場合はエラーを発生させる

    def cartesian_to_spherical(self, x, y, z):
        """
        直交座標を球面座標に変換する関数。

        Args:
            x (float): x 座標。
            y (float): y 座標。
            z (float): z 座標。

        Returns:
            tuple: 球面座標 (r, theta, phi, u, v)。
            r    : 半径。
            theta: 天頂角 (0 <= theta <= pi)。
            phi  : 方位角 (0 <= phi < 2pi)。
            u    : 経度 (度)。
            v    : 緯度 (度)。
        """
        r = np.sqrt(x**2 + y**2 + z**2)  # 動径を計算
        theta = np.arccos(z / r)         # 天頂角を計算 (ラジアン)
        v = np.degrees(np.arcsin(z / r)) # 緯度を計算 (度)
        phi = np.arctan2(y, x)           # 方位角を計算 (ラジアン)
        u = np.degrees(phi)              # 経度を計算 (度)

        return r, theta, phi, u, v

    def get_face_type(self, face_index):
        """
        globe_shape_data から指定された面の face_type を取得する関数。

        Args:
            globe_shape_data (dict): 地球儀形状データ。
            face_index (int): 面のインデックス。

        Returns:
            str: 面のタイプ ('pentagon' または 'hexagon').
        """
        return self._projection_data[face_index]['face_type']

    def get_face_indices(self, face_index):
        """
        globe_shape_data から指定された面の indices を取得する関数。

        Args:
            globe_shape_data (dict): 地球儀形状データ。
            face_index (int): 面のインデックス。

        Returns:
            list: 面の頂点インデックスのリスト。
        """
        return self._faces[face_index]

    def get_face_vertices_data(self, face_index, vertex_index=None, vertex_key=None, dimension=3):
        """
        globe_shape_data から指定された面の頂点データ (インデックスと座標) を取得する関数。
        3Dまたは2D座標を指定できます。

        Args:
            globe_shape_data (dict): 地球儀形状データ。
            face_index (int): 面のインデックス。
            vertex_index (int, optional): 頂点のインデックス. Defaults to None.
            vertex_key (int, optional): indices 内の頂点のインデックス番号. Defaults to None.
            dimension (int, optional): 座標の次元 (3 or 2). Defaults to 3.

        Returns:
            list: 頂点データのリスト. [{'index': n, 'coordinates': [x,y,z], 'coordinates_polar': [r, theta, phi]}...]
                                    または [{'index': n, 'coordinates': [x,y,z]}...] の形式

        Raises:
            TypeError: vertex_index と vertex_key の両方が指定された場合
            ValueError: vertex_index または vertex_key が無効な値の場合
        """
        face_data = self._projection_data[face_index]

        # dimension に応じて vertices を設定
        vertices = face_data['vertices3d'] if dimension == 3 else face_data['vertices2d']

        if vertex_index is not None and vertex_key is not None:
            raise TypeError("vertex_index と vertex_key は同時に指定できません。")

        if vertex_index is not None:
            # vertex_index が指定されている場合
            if vertex_index in vertices:
                vertex_data = vertices[vertex_index]
                coordinates = [vertex_data['x'], vertex_data['y'], vertex_data['z']]
                return [{'index': vertex_index, 'coordinates': coordinates}]
            else:
                raise ValueError(f"面 {face_index} に頂点インデックス {vertex_index} が見つかりません。")

        elif vertex_key is not None:
            # vertex_key が指定されている場合
            try:
                vertex_index_from_key = face_data['indices'][vertex_key]
                vertex_data = vertices[vertex_index_from_key]
                coordinates = [vertex_data['x'], vertex_data['y'], vertex_data['z']]
                return [{'index': vertex_index_from_key, 'coordinates': coordinates}]
            except IndexError:
                raise IndexError(f"面 {face_index} の indices に {vertex_key} 番目の要素が存在しません。")

        else:
            # vertex_index も vertex_key も指定されていない場合、すべての頂点データを返します
            vertices_data = []
            for key, vertex_data in vertices.items():  # vertices を使用
                vertex_index = key
                coordinates = [vertex_data['x'], vertex_data['y'], vertex_data['z']]
                # 2D の場合でも z 座標は vertices2d から取得
                coordinates_polar = [vertex_data['r'], vertex_data['theta'], vertex_data.get('phi', 0)]  # 2D の場合は phi がない可能性があるので、デフォルト値 0 を設定
                vertices_data.append({'index': vertex_index, 'coordinates': coordinates, 'coordinates_polar': coordinates_polar})
            return vertices_data

    def get_face_vertices_data_polar(self, face_index):
        """
        globe_shape_data から指定された面の頂点データを極座標形式で取得する関数。
        [{'index': n, 'polar_coordinates': [r, theta, phi]}...] の形式のリストを返します。
        """
        face_data = self._projection_data[face_index]
        vertices3d = face_data['vertices3d']
        vertices_data = []
        for key, vertex_data in vertices3d.items():
            vertex_index = key  # キーを頂点インデックスとして使用
            polar_coordinates = [vertex_data['r'], vertex_data['theta'], vertex_data['phi']]
            vertices_data.append({'index': vertex_index, 'polar_coordinates': polar_coordinates})
        return vertices_data

    def get_face_vertices_3d(self, face_index):
        """
        globe_shape_data から指定された面の3D座標の頂点リストを取得する関数。
        [{'index': n, 'coordinates': [x, y, z]}, ...] の形式のリストを返します。
        """
        face_data = self._projection_data[face_index]
        vertices3d = face_data['vertices3d']
        vertices_3d = []
        for key, vertex_data in vertices3d.items():
            vertex_index = key  # キーを頂点インデックスとして使用
            coordinates = [vertex_data['x'], vertex_data['y'], vertex_data['z']]
            vertices_3d.append({'index': vertex_index, 'coordinates': coordinates})
        return vertices_3d

    def get_face_vertices_2d(self, face_index):
        """
        globe_shape_data から指定された面の2D座標の頂点リストを取得する関数。
        [{'index': n, 'coordinates': [x, y, z]}, ...] の形式のリストを返します。
        """
        face_data = self._projection_data[face_index]
        vertices2d = face_data['vertices2d']
        vertices_2d = []
        for key, vertex_data in vertices2d.items():
            vertex_index = key  # キーを頂点インデックスとして使用
            coordinates = [vertex_data['x'], vertex_data['y'], vertex_data['z']]
            vertices_2d.append({'index': vertex_index, 'coordinates': coordinates})
        return vertices_2d

    def get_plane_equation_coefficients(self, face_index):
        """
        globe_shape_data から指定された面の平面方程式の係数を取得する関数。
        [a, b, c, d] の形式のリストを返します。
        """
        face_data = self._projection_data[face_index]
        return face_data['plane_equation']  # 修正箇所: plane_equation を使用

    def get_face_normal_vector(self, face_index):
        """
        globe_shape_data から指定された面の法線ベクトルを取得する関数。

        Args:
            globe_shape_data (dict): 地球儀形状データ。
            face_index (int): 面のインデックス。

        Returns:
            list: 法線ベクトル [a, b, c]。
        """
        plane_equation = self._projection_data[face_index]['plane_equation']
        # Access elements by key instead of slicing
        return [plane_equation['a'], plane_equation['b'], plane_equation['c']]

    def get_plane_equation_d(self, face_index):
        """
        globe_shape_data から指定された面の平面方程式の定数項 d を取得する関数。

        Args:
            globe_shape_data (dict): 地球儀形状データ。
            face_index (int): 面のインデックス。

        Returns:
            float: 平面方程式の定数項 d。
        """
        plane_equation = self._projection_data[face_index]['plane_equation']
        return plane_equation['d']  # 'd' キーでアクセスして定数項を取得

    def get_transformation_matrix(self, face_index):
        """
        globe_shape_data から指定された面の回転行列を取得する関数。
        回転行列 (3x3 NumPy配列) を返します。
        """
        face_data = self._projection_data[face_index]
        return face_data['transformation_matrix']  # 回転行列を返す

    def get_translation_vector(self, face_index):
        """
        globe_shape_data から指定された面の平行移動ベクトルを取得する関数。
        平行移動ベクトル (3要素のNumPy配列) を返します。
        """
        face_data = self._projection_data[face_index]
        return face_data['translation_vector']  # 平行移動ベクトルを返す

    def get_face_center3d(self, face_index):
        """
        globe_shape_data から指定された面の中心座標 (3次元) を取得する関数。
        [x, y, z] 形式のリストを返します。
        """
        face_data = self._projection_data[face_index]  # face_index を使って面のデータを取得
        center_data = face_data["center3d"]  # 辞書形式のデータを取得
        return [center_data["x"], center_data["y"], center_data["z"]]  # [x, y, z] の形式で返す

    def get_face_center2d(self, face_index):
        """
        globe_shape_data から指定された面の中心座標 (2次元) を取得する関数。
        [x, y] 形式のリストを返します。
        """
        face_data = self._projection_data[face_index]  # face_index を使って面のデータを取得
        center_data = face_data["center2d"]  # 辞書形式のデータを取得
        return [center_data["x"], center_data["y"], center_data["z"]]  # [x, y] の形式で返す

    def get_edge_vector(self, face_index, vertex_key1=None, vertex_key2=None, vertex_index1=None, vertex_index2=None, dimension=3):
        """
        globe_shape_data から指定された面の指定された2つの頂点を結ぶ辺のベクトルを取得する関数。
        3Dまたは2D座標を指定できます。

        Args:
            globe_shape_data (dict): 地球儀形状データ。
            face_index (int): 面のインデックス。
            vertex_key1 (int, optional): 始点の頂点のインデックス番号 (vertex_key を使用する場合). Defaults to None.
            vertex_key2 (int, optional): 終点の頂点のインデックス番号 (vertex_key を使用する場合). Defaults to None.
            vertex_index1 (int, optional): 始点の頂点のインデックス (vertex_index を使用する場合). Defaults to None.
            vertex_index2 (int, optional): 終点の頂点のインデックス (vertex_index を使用する場合). Defaults to None.
            dimension (int, optional): 座標の次元 (3 or 2). Defaults to 3.

        Returns:
            numpy.ndarray: 辺のベクトル。
        """

        # vertex_key を使用する場合
        if vertex_key1 is not None:
            vertex1_data = self.get_face_vertices_data(face_index, vertex_key=vertex_key1, dimension=dimension)
        # vertex_index を使用する場合
        elif vertex_index1 is not None:
            vertex1_data = self.get_face_vertices_data(face_index, vertex_index=vertex_index1, dimension=dimension)
        else:
            raise ValueError("vertex_key1 または vertex_index1 のいずれかを指定してください。")

        # vertex_key を使用する場合
        if vertex_key2 is not None:
            vertex2_data = self.get_face_vertices_data(face_index, vertex_key=vertex_key2, dimension=dimension)
        # vertex_index を使用する場合
        elif vertex_index2 is not None:
            vertex2_data = self.get_face_vertices_data(face_index, vertex_index=vertex_index2, dimension=dimension)
        else:
            raise ValueError("vertex_key2 または vertex_index2 のいずれかを指定してください。")

        # 頂点座標を取得
        vertex1_coords = vertex1_data[0]['coordinates']
        vertex2_coords = vertex2_data[0]['coordinates']


        # 辺のベクトルを計算
        edge_vector = np.array(vertex2_coords) - np.array(vertex1_coords)

        return edge_vector

    def get_earth_radius(self):
        """
        globe_shape_data から地球の半径を取得する関数。
        """
        # constant_data から earth_radius を取得するように変更
        return self._constants['earth_radius']

    def get_distance_side5(self):
        """
        globe_shape_data から五角形の辺の長さを取得する関数。
        """
        return self._constants['distance_side5']

    def get_distance_side6(self):
        """
        globe_shape_data から六角形の辺の長さを取得する関数。
        """
        return self._constants['distance_side6']

    def get_face_radius_pentagon(self):
        """
        globe_shape_data から五角形の外接円の半径を取得する関数。
        """
        return self._constants['face_radius_pentagon']

    def get_face_radius_hexagon(self):
        """
        globe_shape_data から六角形の外接円の半径を取得する関数。
        """
        return self._constants['face_radius_hexagon']

    def save_to_file(self, filename):
        """データをファイルに保存します。"""
        # データのシリアライズ（JSONなど）を行う処理
        pass

    def load_from_file(self, filename):
        """ファイルからデータを読み込みます。"""
        # ファイルからのデータ読み込みとデシリアライズを行う処理
        pass
