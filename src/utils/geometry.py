'''
このファイルは主に、座標変換をする関数群が入ってます。
'''
import numpy as np


def cartesian_to_spherical(x, y, z):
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

def cartesian_to_polar(x, y):
    """
    直交座標を極座標に変換する関数。

    Args:
        x (float): x 座標。
        y (float): y 座標。

    Returns:
        tuple: 極座標 (r, theta)。
            r: 半径。
            theta: 角度 (0 <= theta < 2pi)。
    """
    r = np.sqrt(x**2 + y**2)
    theta = np.arctan2(y, x)

    return r, theta

def polar_to_cartesian(r, theta):
    """
    極座標を直交座標に変換する関数。

    Args:
        r (float): 半径。
        theta (float): 角度（ラジアン）。

    Returns:
        tuple: 直交座標 (x, y)。
            x: x 座標。
            y: y 座標。
    """
    x = r * np.cos(theta)
    y = r * np.sin(theta)

    return x, y


def spherical2lonlat(theta, phi):
    '''
    球面座標を経度(u or longitude)、緯度(v or latitude)に変換する関数

    球面座標(theta, phi)を、経度(u or longitude)、緯度(v or latitude)に変換します。

    
    Args:
        theta: 球面座標の極角（ラジアン）
        phi: 球面座標の方位角（ラジアン）
    
    Returns:
        座標 (経度、緯度) のタプル（度）
    注意: WGS84楕円体上ではありません。

    >>> theta, phi = spherical2lonlat(theta=0.017453, phi=3.124139)
    >>> 'theta={:.6f}, phi={:.6f}'.format(theta, phi)
    'u or longitude = 179, v or latitude = 89'
    '''
    # 球面座標を直交座標に変換
    x = theta * np.cos(phi)
    y = theta * np.sin(phi)
    
    # 直交座標から経度と緯度を計算
    # ラジアンで計算して、精度の低下を避ける
    u = np.atan2(y, x)  # -π から π の範囲内
    v = np.asin(theta)      # -π/2 から π/2 の範囲内
    
    # 結果を度に変換（必要であれば）
    if True:  # このフラグを False にするとラジアンで返すことができます
        u *= (180 / np.pi)
        v *= (180 / np.pi)

    return u, v  # 経度、緯度


def create_adjacency_data_by_intersection_ordered_revised(face_data):
    """
    face_data から adjacency_data を作成する関数 (積集合を用いた方法、探索の順番を維持、修正版)
    指定された頂点ペアの順番で隣接面を探索
    すべての面を探索対象とする

    Args:
        face_data (dict): face_data 辞書

    Returns:
        dict: adjacency_data 辞書
    """

    adjacency_data = {}
    for face_index1 in range(len(face_data['faces'])):
        adjacency_data[face_index1] = []
        indices1 = face_data['faces'][face_index1]  # 現在の面の頂点インデックス

        # 頂点ペアの順番で隣接面を探索
        for i in range(len(indices1)):
            v1 = indices1[i]
            v2 = indices1[(i + 1) % len(indices1)]  # 次の頂点 (最後の頂点は最初の頂点と繋がる)
            edge_set = {v1, v2}  # 頂点ペアを集合に変換

            # 他のすべての面を調べる
            for face_index2 in range(len(face_data['faces'])):
                if face_index1 != face_index2:
                    indices2 = set(face_data['faces'][face_index2])  # 比較対象の面の頂点インデックス (集合に変換)

                    # 頂点ペアが他の面に含まれていれば、隣接していると判定
                    if edge_set.issubset(indices2):
                        adjacency_data[face_index1].append(face_index2)
                        break  # 隣接する面が見つかったらループを抜ける

    return adjacency_data
