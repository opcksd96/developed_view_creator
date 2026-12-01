"""
幾何投影エンジン「Developed View Creator」- 幾何形状JSONジェネレーター

このスクリプトは、geometry_builder.py を呼び出し、
正四面体、正六面体、正八面体、正十二面体、正二十面体、および切頂二十面体の
6つの立体図形の頂点・面接続グラフデータを、正しい原点中心・極整列のジオメトリで生成し、
`data/geometry/` フォルダへ JSON ファイル形式として保存・キャッシュします。
"""

import os
import json
import numpy as np

# パス解決のため
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from src.shape_generator.geometry_builder import generate_shape_by_type
from src.shape_generator.connection_graph import ConnectionGraph

def main():
    # 保存先ディレクトリの設定
    output_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../data/geometry"))
    os.makedirs(output_dir, exist_ok=True)
    
    shapes = [
        'tetrahedron',
        'cube',
        'octahedron',
        'dodecahedron',
        'icosahedron',
        'truncated_icosahedron'
    ]
    
    print("====================================================")
    print("   Developed View Creator - Geometry JSON Generator")
    print("====================================================")
    print(f"Output directory: {output_dir}\n")
    
    for shape in shapes:
        print(f"Generating and aligning '{shape}'...")
        try:
            vertices, faces = generate_shape_by_type(shape)
            
            # JSON保存用データ構造（接続グラフデータモデル）
            # vertices: [[x, y, z], ...]
            # faces: [[v0_idx, v1_idx, ...], ...]
            
            graph = ConnectionGraph(vertices, faces)
            
            data_model = {
                "shape": shape,
                "vertices": vertices,
                "faces": faces,
                "connection_graph": graph.to_dict()
            }
            
            # 保存ファイルの決定
            filename = f"{shape}.json"
            filepath = os.path.join(output_dir, filename)
            
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(data_model, f, indent=4, ensure_ascii=False)
                
            print(f" -> Successfully saved to {filepath}")
            print(f"    (Vertices: {len(vertices)}, Faces: {len(faces)})")
            
            # 簡易検証ログ
            v_arr = np.array(vertices)
            center = np.mean(v_arr, axis=0)
            norms = np.linalg.norm(v_arr, axis=1)
            print(f"    [Verify] Center of mass: {center}")
            print(f"    [Verify] Min Norm: {np.min(norms):.4f}, Max Norm: {np.max(norms):.4f}")
            
            if shape == 'tetrahedron':
                # 頂点0が北極 (0,0,1) 方向、底面中心が南極 (0,0,-1) 方向か
                print(f"    [Verify] Top Vertex (V0): {vertices[0]}")
                bottom_idx = faces[3] # 最後の面が底面
                bottom_center = np.mean(v_arr[bottom_idx], axis=0)
                print(f"    [Verify] Bottom Center: {bottom_center} (direction: {bottom_center / np.linalg.norm(bottom_center)})")
            elif shape in ['cube', 'dodecahedron', 'truncated_icosahedron']:
                # 対蹠的な面の中心が極にあるか
                face0_center = np.mean(v_arr[faces[0]], axis=0)
                print(f"    [Verify] Face0 Center: {face0_center} (direction: {face0_center / np.linalg.norm(face0_center)})")
            elif shape in ['octahedron', 'icosahedron']:
                # 対蹠的な頂点が極にあるか
                print(f"    [Verify] Pole Vertex: {vertices[4] if shape == 'octahedron' else vertices[0]}")
            
            print("-" * 50)
            
        except Exception as e:
            print(f" [ERROR] Failed to generate {shape}: {e}")
            import traceback
            traceback.print_exc()
            print("-" * 50)

    print("\nAll shape geometries generated and cached successfully!")

if __name__ == "__main__":
    main()
