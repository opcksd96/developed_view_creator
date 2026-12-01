import numpy as np


class ConnectionGraph:
    """
    多面体の接続関係と幾何学的特性を管理するクラス。
    各面がXY平面に平行に並ぶように、再配置するための基礎データを提供します。
    """
    def __init__(self, vertices, faces):
        self.vertices = np.array(vertices)
        if isinstance(faces, dict):
            self.faces = faces
        else:
            self.faces = {i: list(face) for i, face in enumerate(faces)}
        self.face_count = len(self.faces)
        
        # 1. 辺の接続グラフの構築 (Edge -> Faces)
        self.edge_to_faces = self._build_edge_to_faces()
        
        # 2. 面の接続グラフの構築 (Face -> Neighbors)
        self.face_adjacency = self._build_face_adjacency()
        
        # 3. 各面の法線ベクトルと裏表判定用データの計算
        self.face_normals = self._calculate_face_normals()

    def _build_edge_to_faces(self):
        edge_map = {}
        for f_idx, v_indices in self.faces.items():
            n = len(v_indices)
            for i in range(n):
                v1 = v_indices[i]
                v2 = v_indices[(i + 1) % n]
                edge = tuple(sorted((int(v1), int(v2))))
                if edge not in edge_map:
                    edge_map[edge] = []
                edge_map[edge].append(f_idx)
        return edge_map

    def _build_face_adjacency(self):
        adj = {i: [] for i in range(self.face_count)}
        for edge, connected_faces in self.edge_to_faces.items():
            if len(connected_faces) == 2:
                f1, f2 = connected_faces
                adj[f1].append({'neighbor': f2, 'edge': edge})
                adj[f2].append({'neighbor': f1, 'edge': edge})
        return adj

    def _calculate_face_normals(self):
        normals = {}
        for f_idx, v_indices in self.faces.items():
            # 最初の3点を使用して法線を計算
            p0 = self.vertices[v_indices[0]]
            p1 = self.vertices[v_indices[1]]
            p2 = self.vertices[v_indices[2]]
            
            v1 = p1 - p0
            v2 = p2 - p0
            normal = np.cross(v1, v2)
            norm = np.linalg.norm(normal)
            if norm > 0:
                normal = normal / norm
            
            # 中心点を計算して法線が外向きか確認
            center = np.mean([self.vertices[i] for i in v_indices], axis=0)
            if np.dot(normal, center) < 0:
                normal = -normal
                
            normals[f_idx] = normal.tolist()
        return normals

    def get_shared_edge(self, f1, f2):
        """2つの面が共有する辺を取得します。"""
        v1 = set(self.faces[f1])
        v2 = set(self.faces[f2])
        shared = list(v1.intersection(v2))
        if len(shared) == 2:
            return tuple(sorted((int(shared[0]), int(shared[1]))))
        return None

    def get_opposite_vertex(self, face_index, edge):
        """面の中で、指定された辺に含まれない頂点（または中心に近い代表点）を返します。"""
        # 単純化のため、面内の全頂点の平均（中心）を返す
        return np.mean([self.vertices[i] for i in self.faces[face_index]], axis=0).tolist()

    def to_dict(self):
        """
        JSONへシリアライズ可能な辞書形式でデータを返します。
        """
        # edge_to_facesのキーはタプルなので、文字列に変換
        edge_to_faces_serializable = {f"{edge[0]}-{edge[1]}": faces for edge, faces in self.edge_to_faces.items()}
        
        # face_adjacencyのedgeも配列に変換
        face_adjacency_serializable = {}
        for f_idx, adj_list in self.face_adjacency.items():
            face_adjacency_serializable[str(f_idx)] = [
                {
                    'neighbor': adj['neighbor'],
                    'edge': list(adj['edge'])
                } for adj in adj_list
            ]
            
        return {
            'edge_to_faces': edge_to_faces_serializable,
            'face_adjacency': face_adjacency_serializable,
            'face_normals': {str(k): v for k, v in self.face_normals.items()}
        }
