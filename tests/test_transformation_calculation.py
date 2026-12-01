import unittest
import numpy as np
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.shape_generator.transformation_calculation import compute_rotation_matrix, compute_translation_vector, compute_transformation_matrices

class TestTransformationCalculation(unittest.TestCase):
    def test_compute_rotation_matrix(self):
        # 90 degrees rotation around Z axis
        theta = np.pi / 2
        rot_z = np.array([
            [np.cos(theta), -np.sin(theta), 0],
            [np.sin(theta),  np.cos(theta), 0],
            [0,             0,              1]
        ])
        
        source_points = np.array([
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0]
        ])
        
        target_points = source_points @ rot_z.T
        
        computed_rot = compute_rotation_matrix(source_points, target_points)
        np.testing.assert_almost_equal(computed_rot, rot_z, decimal=5)
        
    def test_compute_translation_vector(self):
        source_points = np.array([
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0]
        ])
        
        # Identity rotation
        rot_matrix = np.eye(3)
        
        translation = np.array([5.0, -3.0, 2.0])
        target_points = source_points + translation
        
        computed_trans = compute_translation_vector(source_points, target_points, rot_matrix)
        np.testing.assert_almost_equal(computed_trans, translation, decimal=5)

    def test_compute_transformation_matrices(self):
        vertices = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0]
        ]
        faces = [[0, 1, 2]]
        
        # Create a mock development_data
        # target coordinates are translated by [10, 20] and z=0
        development_data = {
            0: {
                "coordinates": [
                    [0, 10.0, 20.0],
                    [1, 11.0, 20.0],
                    [2, 10.0, 21.0]
                ]
            }
        }
        
        rot_matrices, trans_vectors = compute_transformation_matrices(vertices, faces, development_data)
        
        self.assertIn(0, rot_matrices)
        self.assertIn(0, trans_vectors)
        
        # Verify the rotation is identity
        np.testing.assert_almost_equal(rot_matrices[0], np.eye(3), decimal=5)
        
        # Verify the translation is [10.0, 20.0, 0.0]
        np.testing.assert_almost_equal(trans_vectors[0], [10.0, 20.0, 0.0], decimal=5)

if __name__ == '__main__':
    unittest.main()
