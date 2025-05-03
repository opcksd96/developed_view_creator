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
        faces_data = [[] * 32]
        for face_index in range(len(faces)):
            faces_data[face_index] = faces[face_index]
        return faces_data

    def initialize_projection_data(self, vertices, faces):
        """projection_data を初期化する関数"""
        face_type = self.register_face_types(faces)
        vertices3d = self.register_face_vertices(vertices, faces)
        center3d = self.calculate_center3d(vertices3d)
        plane_equation = self.calculate_plane_equation(vertices3d, center3d)
        projection_data = {}
        for i in range(32):
            projection_data[i] = {
                'face_type': face_type[i],
                'vertices3d': vertices3d[i],
                'vertices2d': {},
                'center3d': center3d[i],
                'center2d': {},
                "plane_equation": plane_equation[i],
                "transformation_matrix": [],
                "translation_vector": [],
            }
        return projection_data

    def register_face_types(self, faces):
        """各面の形状を登録する関数"""
        face_type = []
        for face_index in range(len(faces)):
            face_type = 'pentagon' if len(faces[face_index]) == 5 else 'hexagon'
        return face_type

    def register_face_vertices(self, vertices, faces):
        """面の頂点座標を登録する関数"""
        vertices3d = {}
        for face_index, vertices_indices in faces.items():
            for vertex_index in vertices_indices:
                vertices3d[face_index] = {}
                vertices3d[face_index][vertex_index] = vertices[vertex_index]
        return vertices3d

    def calculate_center3d(self, vertices3d_data):
        """center3d を計算する関数"""
        center3d = {}
        for face_index in range(len(vertices3d_data)):
            vertices3d = self.get_face_vertices_3d(face_index)
            vertices3d_list = list()
            for vertex3d in vertices3d:
                vertices3d_list.append(vertex3d['coordinates'])
            x, y, z = np.mean(vertices3d_list, axis=0)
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

    def calculate_plane_equation(self, vertices3d_data, center3d_data):
        """各面の平面方程式を計算する関数"""
        plane_equation = {}
        for face_index in range(len(vertices3d_data)):
            vertices3d = self.get_face_vertices_3d(face_index)
            coordinates = list()
            for vertex3d in vertices3d:
                coordinates.append(vertex3d['coordinates'])
            center3d = self.get_face_center3d(face_index)
            v1 = np.array(coordinates[1]) - np.array(coordinates[0])
            v2 = np.array(coordinates[2]) - np.array(coordinates[0])
            normal_vector = np.cross(v1, v2)
            normal_vector = normal_vector / np.linalg.norm(normal_vector)
            a, b, c = normal_vector
            d = -np.dot(normal_vector, center3d)
            plane_equation[face_index] = {
                'a': self.set_near_zero_to_zero(a),
                'b': self.set_near_zero_to_zero(b),
                'c': self.set_near_zero_to_zero(c),
                'd': self.set_near_zero_to_zero(d)
            }
        return plane_equation

    def calculate_face_constants(self, projection_data):
        """
        地球の半径（切頂二十面体の中心から頂点までの距離）と、
        正五角形と正六角形の面の中心から頂点までの距離と辺までの距離を計算し、
        globe_shape_data['constants'] に格納する関数

        Args:
            globe_shape_data (dict): globe_shape_data 辞書
        """
        # face_data['faces'][0] (pentagon) の vertices3d を使用
        pentagon_vertices = projection_data['vertices3d'][0]
        pentagon_center = projection_data['center3d'][0]

        # face_data['faces'][12] (hexagon) の vertices3d を使用
        hexagon_vertices = projection_data['vertices3d'][12]
        hexagon_center = projection_data['center3d'][12]

        # 地球の半径（切頂二十面体の中心から頂点までの距離を計算）
        earth_radius = np.linalg.norm(
            np.array([
                pentagon_vertices[list(pentagon_vertices.keys())[0]]['x'] ,
                pentagon_vertices[list(pentagon_vertices.keys())[0]]['y'] ,
                pentagon_vertices[list(pentagon_vertices.keys())[0]]['z']
            ])
        )

        # 正五角形の面の中心から頂点までの距離を計算
        face_radius_pentagon = np.linalg.norm(
            np.array([
                pentagon_vertices[list(pentagon_vertices.keys())[0]]['x'], pentagon_vertices[list(pentagon_vertices.keys())[0]]['y'], pentagon_vertices[list(pentagon_vertices.keys())[0]]['z']])
                - np.array([pentagon_center['x'], pentagon_center['y'], pentagon_center['z']]))

        # 正六角形の面の中心から頂点までの距離を計算
        face_radius_hexagon = np.linalg.norm(
            np.array([
                hexagon_vertices[list(hexagon_vertices.keys())[0]]['x'],hexagon_vertices[list(hexagon_vertices.keys())[0]]['y'],hexagon_vertices[list(hexagon_vertices.keys())[0]]['z']])
                - np.array([hexagon_center['x'], hexagon_center['y'], hexagon_center['z']
            ])
        )

        # 頂点の座標を numpy 配列に変換
        vertex_coords = np.array([[
            pentagon_vertices[v_index]['x'] , 
            pentagon_vertices[v_index]['y'] ,
            pentagon_vertices[v_index]['z'] ,
        ] for v_index in pentagon_vertices])
        center_coord = np.array([
            pentagon_center['x'] , 
            pentagon_center['y'] ,
            pentagon_center['z'] ,
        ])

        # 中心から辺までの距離を計算 (辺のベクトルを利用)
        side_vector = vertex_coords[1] - vertex_coords[0]  # 辺のベクトル
        distance_side5 = np.linalg.norm(vertex_coords[0] - center_coord + 0.5 * side_vector)  # 修正

        # 頂点の座標を numpy 配列に変換
        vertex_coords = np.array([[
            hexagon_vertices[v_index]['x'], 
            hexagon_vertices[v_index]['y'],
            hexagon_vertices[v_index]['z'],
            ] for v_index in hexagon_vertices])
        center_coord = np.array([hexagon_center['x'], hexagon_center['y'], hexagon_center['z']])

        # 中心から辺までの距離を計算 (辺のベクトルを利用)
        side_vector = vertex_coords[1] - vertex_coords[0]  # 辺のベクトル
        distance_side6 = np.linalg.norm(vertex_coords[0] - center_coord + 0.5 * side_vector) # 修正

        constants = {
            "earth_radius": self.set_near_zero_to_zero(earth_radius),  # 地球(儀)の半径
            "inner_radius_pentagon": self.set_near_zero_to_zero(distance_side5),  # 正五角形の面の中心から辺までの距離（旧: distance_side5)
            "inner_radius_hexagon":  self.set_near_zero_to_zero(distance_side6),  # 正六角形の面の中心から辺までの距離（旧: distance_side6)
            "outer_radius_pentagon": self.set_near_zero_to_zero(face_radius_pentagon),  # 正五角形の面の中心から頂点までの距離(旧: face_)
            "outer_radius_hexagon":  self.set_near_zero_to_zero(face_radius_hexagon)  # 正六角形の面の中心から頂点までの距離(旧: face_)
        }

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
