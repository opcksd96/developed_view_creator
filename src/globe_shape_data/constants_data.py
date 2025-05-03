'''
    constantsのデータ構造
    constants = {
        "earth_radius": np.float64()            # 地球(儀)（3d立体の外接仮想球面）の半径
        "inner_radius_pentagon": np.float64()   # 正五角形の面の中心から辺までの距離（旧: distance_side5)
        "inner_radius_hexagon":  np.float64()   # 正六角形の面の中心から辺までの距離（旧: distance_side6)
        "outer_radius_pentagon": np.float64()   # 正五角形の面の中心から頂点までの距離(旧: face_)
        "outer_radius_hexagon":  np.float64()   # 正六角形の面の中心から頂点までの距離(旧: face_)
        }
'''
import numpy as np
import pandas as pd


class ConstantsData:
    def __init__(self, vertices = None, faces = None):
        if vertices is not None and faces is not None:
            self.__vertices = vertices
            self.__faces = faces
        
            #* 3d立体の仮想外接球の半径の値を計算
            self._earth_radius = np.linalg.norm(
                [np.float64(vertices[0][0]), 
                np.float64(vertices[0][1]), 
                np.float64(vertices[0][2])])

            #* 正五角形の面の中心から頂点(outer)と辺(inner)までの距離を計算
            coordinates = [vertices[index] for index in faces[0]]
            vertex0 = np.array(coordinates[0])
            vertex1 = np.array(coordinates[1])
            mean_point = (vertex1 - vertex0) / 2

            df = pd.DataFrame(coordinates, columns=['x', 'y', 'z'])
            center = np.array([df['x'].mean(), df['y'].mean(), df['z'].mean()])
        
            self._inner_radius_pentagon = np.linalg.norm(mean_point - center)
            self._outer_radius_pentagon = np.linalg.norm(vertex0 - center)

            #* 正六角形の面の中心から頂点(outer)と辺(inner)までの距離を計算
            coordinates12 = [vertices[index] for index in faces[12]]
            vertex12_0 = np.array(coordinates12[0])
            vertex12_1 = np.array(coordinates12[1])
            mean_point12 = (vertex12_1 - vertex12_0) / 2
            df12 = pd.DataFrame(coordinates12, columns=['x', 'y', 'z'])
            center12 = np.array([df12['x'].mean(), df12['y'].mean(), df12['z'].mean()])

            self._inner_radius_hexagon  = np.linalg.norm(mean_point12 - center12)
            self._outer_radius_hexagon  = np.linalg.norm(vertex12_0 - center12)

    @property
    def earth_radius(self):
        """3dポリゴンの疑似外接球の半径の値を返します。"""
        return self._earth_radius

    @earth_radius.setter
    def earth_radius(self, value):
        """3dポリゴンの疑似外接球の半径の値を設定します。"""
        self._earth_radius = value

    @property
    def inner_radius_hexagon(self):
        """正六角形の面の中心から辺までの距離を返します。"""
        return self._inner_radius_hexagon

    @inner_radius_hexagon.setter
    def inner_radius_hexagon(self, value):
        """正六角形の面の中心から辺までの距離を設定します。"""
        self._inner_radius_hexagon = value

    @property
    def outer_radius_pentagon(self):
        """正五角形の面の中心から頂点までの距離を返します。"""
        return self._outer_radius_pentagon

    @outer_radius_pentagon.setter
    def outer_radius_pentagon(self, value):
        """正五角形の面の中心から頂点までの距離を設定します。"""
        self._outer_radius_pentagon = value

    @property
    def outer_radius_hexagon(self):
        """正六角形の面の中心から頂点までの距離を返します。"""
        return self._outer_radius_hexagon

    @outer_radius_hexagon.setter
    def outer_radius_hexagon(self, value):
        """正六角形の面の中心から頂点までの距離を設定します。"""
        self._outer_radius_hexagon = value
    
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
