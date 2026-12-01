import json
import os

def load_shape_from_json(shape_type):
    """
    data/geometry/ 配下の統一化JSONファイルから、原点中心・極整列済みの頂点と面構成データをロードします。
    
    Args:
        shape_type (str): 形状の種別 ('tetrahedron', 'cube', 'octahedron', 'dodecahedron', 
                          'icosahedron', 'truncated_icosahedron', 'gores' 等)
                          
    Returns:
        tuple: (vertices, faces)
            - vertices (list of list of float): 3次元頂点座標のリスト [[x, y, z], ...]
            - faces (list of list of int): 各面を構成する頂点インデックスのリスト [[v0, v1, v2, ...], ...]
    """
    # プロジェクトルートからの相対パスで data/geometry フォルダを特定
    _HERE = os.path.dirname(os.path.abspath(__file__))
    json_path = os.path.abspath(os.path.join(_HERE, "..", "..", "data", "geometry", f"{shape_type}.json"))
    
    if not os.path.exists(json_path):
        raise FileNotFoundError(f"Geometry JSON file not found for shape: {shape_type} at {json_path}")
        
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
        
    vertices = data.get('vertices', [])
    faces = data.get('faces', [])
    
    # 舟型 (gores.json) など、面データが辞書形式や他の形式である場合の正規化
    if isinstance(faces, dict):
        # キーが文字列のインデックスの場合、数値キーのリストに変換
        sorted_keys = sorted(faces.keys(), key=lambda x: int(x))
        faces = [faces[k] for k in sorted_keys]
        
    return vertices, faces
