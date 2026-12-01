import os

import numpy as np


def load_hipparcos_stars(file_path, mag_limit=1.5):
    """
    Hipparcos恒星カタログ(hip_main.dat)から指定された等級より明るい星を読み込みます。
    
    Args:
        file_path (str): hip_main.datへのパス
        mag_limit (float): 等級の閾値（これより数値が小さい＝明るい星を抽出）
        
    Returns:
        list: 恒星データのリスト。各要素は辞書 {'id': int, 'ra': float, 'dec': float, 'mag': float}
    """
    stars = []
    if not os.path.exists(file_path):
        print(f"Warning: Star data file not found at {file_path}")
        return stars

    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.split('|')
            if len(parts) < 10:
                continue
            
            try:
                # Vmagは6番目のフィールド (index 5)
                mag_str = parts[5].strip()
                if not mag_str:
                    continue
                mag = float(mag_str)
                
                if mag <= mag_limit:
                    # RAdegは9番目 (index 8), DEdegは10番目 (index 9)
                    ra = float(parts[8].strip())
                    dec = float(parts[9].strip())
                    hip_id = int(parts[1].strip())
                    
                    stars.append({
                        'id': hip_id,
                        'ra': ra,
                        'dec': dec,
                        'mag': mag
                    })
            except (ValueError, IndexError):
                continue
                
    return stars

def stars_to_3d_vectors(stars):
    """
    RA, Decを3D単位ベクトルに変換します。
    
    Args:
        stars (list): load_hipparcos_starsで返されたリスト
        
    Returns:
        np.ndarray: (N, 3) の配列
    """
    vectors = []
    for star in stars:
        ra_rad = np.radians(star['ra'])
        dec_rad = np.radians(star['dec'])
        
        # 標準的な天球座標系から直交座標系への変換
        # x = cos(dec) * cos(ra)
        # y = cos(dec) * sin(ra)
        # z = sin(dec)
        x = np.cos(dec_rad) * np.cos(ra_rad)
        y = np.cos(dec_rad) * np.sin(ra_rad)
        z = np.sin(dec_rad)
        
        vectors.append([x, y, z])
        
    return np.array(vectors)

def get_hip_lookup_table(file_path):
    """
    全恒星のRA, Decのルックアップテーブルを作成します。
    星座線の描画に必要です。
    """
    lookup = {}
    if not os.path.exists(file_path):
        return lookup

    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.split('|')
            if len(parts) < 10:
                continue
            try:
                hip_id = int(parts[1].strip())
                ra = float(parts[8].strip())
                dec = float(parts[9].strip())
                lookup[hip_id] = {'ra': ra, 'dec': dec}
            except (ValueError, IndexError):
                continue
    return lookup

def load_constellation_lines(file_path, hip_lookup):
    """
    constellationship.fab から星座線を読み込みます。
    
    Returns:
        list: 星座線のリスト。各要素は (v1, v2) のタプル（3Dベクトル）。
    """
    lines = []
    if not os.path.exists(file_path):
        return lines

    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.split()
            if len(parts) < 3:
                continue
            
            # parts[0]: 略称, parts[1]: セグメント数, parts[2:]: HIP IDのペア
            const_name = parts[0]
            try:
                num_segments = int(parts[1])
                hip_ids = [int(hid) for hid in parts[2:]]
                
                for i in range(num_segments):
                    id1 = hip_ids[2*i]
                    id2 = hip_ids[2*i+1]
                    
                    if id1 in hip_lookup and id2 in hip_lookup:
                        v1 = _to_3d(hip_lookup[id1])
                        v2 = _to_3d(hip_lookup[id2])
                        lines.append((const_name, v1, v2))
            except (ValueError, IndexError):
                continue
    return lines

def _to_3d(pos):
    ra_rad = np.radians(pos['ra'])
    dec_rad = np.radians(pos['dec'])
    x = np.cos(dec_rad) * np.cos(ra_rad)
    y = np.cos(dec_rad) * np.sin(ra_rad)
    z = np.sin(dec_rad)
    return np.array([x, y, z])
