import unittest
import numpy as np
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.shape_generator.geometry_builder import generate_shape_by_type
from src.shape_generator.connection_graph import ConnectionGraph

class TestConnectionGraph(unittest.TestCase):
    def test_connection_graph_properties(self):
        shapes = [
            'tetrahedron',
            'cube',
            'octahedron',
            'dodecahedron',
            'icosahedron',
            'truncated_icosahedron'
        ]
        
        for shape in shapes:
            with self.subTest(shape=shape):
                vertices, faces = generate_shape_by_type(shape)
                graph = ConnectionGraph(vertices, faces)
                
                # Verify that each edge is shared by exactly 2 faces (closed polyhedron property)
                for edge, connected_faces in graph.edge_to_faces.items():
                    self.assertEqual(len(connected_faces), 2, f"{shape}: Edge {edge} is not shared by exactly 2 faces (found {len(connected_faces)}).")
                
                # Euler's formula: V - E + F = 2
                V = len(vertices)
                E = len(graph.edge_to_faces)
                F = len(faces)
                self.assertEqual(V - E + F, 2, f"{shape}: Euler's formula V-E+F=2 not satisfied. V={V}, E={E}, F={F}")
                
                # Verify face_adjacency has the correct number of neighbors
                for f_idx, neighbors in graph.face_adjacency.items():
                    # Number of neighbors for a face should match its number of edges (vertices)
                    expected_neighbors = len(faces[f_idx])
                    self.assertEqual(len(neighbors), expected_neighbors, f"{shape}: Face {f_idx} has {len(neighbors)} neighbors, expected {expected_neighbors}.")
                    
                    # Verify each neighbor is valid and mutual
                    for adj in neighbors:
                        neighbor_idx = adj['neighbor']
                        shared_edge = adj['edge']
                        self.assertIn(shared_edge, graph.edge_to_faces)
                        self.assertIn(f_idx, graph.edge_to_faces[shared_edge])
                        self.assertIn(neighbor_idx, graph.edge_to_faces[shared_edge])

if __name__ == '__main__':
    unittest.main()
