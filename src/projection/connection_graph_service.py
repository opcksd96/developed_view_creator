import os
import pickle
import traceback
from src.shape_generator.connection_graph import ConnectionGraph
from src.shape_generator.json_loader import load_shape_from_json

class ConnectionGraphService:
    """
    多面体の接続関係（ConnectionGraph）の構築、およびキャッシュロード・セーブを制御するサービス。
    計算負荷の高い接続関係の構築をキャッシュ化することで、2回目以降の処理スピードを最大化します。
    """
    
    @staticmethod
    def get_or_create_graph(shape_type):
        """
        指定された幾何形状の接続グラフを取得します。
        キャッシュが存在する場合は優先的にロードし、存在しない場合はJSONから読み込んで新規に構築・キャッシュ保存します。
        
        Args:
            shape_type (str): 形状の種別 ('tetrahedron', 'cube', 'octahedron', 'dodecahedron', 
                              'icosahedron', 'truncated_icosahedron', 'gores' 等)
                              
        Returns:
            ConnectionGraph: 接続グラフオブジェクト
        """
        # キャッシュディレクトリの確保
        _HERE = os.path.dirname(os.path.abspath(__file__))
        cache_dir = os.path.abspath(os.path.join(_HERE, "..", "..", ".cache", "connection_graphs"))
        os.makedirs(cache_dir, exist_ok=True)
        cache_path = os.path.join(cache_dir, f"{shape_type}.pkl")
        
        # 1. キャッシュが存在すればロードを試みる
        if os.path.exists(cache_path):
            try:
                print(f"[Cache] Loading cached connection graph for {shape_type} from {cache_path}")
                with open(cache_path, 'rb') as f:
                    graph = pickle.load(f)
                return graph
            except Exception as e:
                print(f"[Warning] Failed to load connection graph cache: {e}. Rebuilding...")
                
        # 2. キャッシュがなければJSONからロードして新規構築
        print(f"[Build] Rebuilding connection graph for {shape_type} from JSON")
        vertices, faces = load_shape_from_json(shape_type)
        graph = ConnectionGraph(vertices, faces)
        
        # 3. キャッシュ保存を試みる
        try:
            with open(cache_path, 'wb') as f:
                pickle.dump(graph, f)
            print(f"[Cache] Saved connection graph cache for {shape_type} to {cache_path}")
        except Exception as e:
            print(f"[Warning] Failed to save connection graph cache: {e}")
            traceback.print_exc()
            
        return graph
