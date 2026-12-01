import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.shape_generator.polyhedron_generator import PolyhedronShapeData


def test_generate_truncated_icosahedron():
    poly = PolyhedronShapeData('truncated_icosahedron')
    assert len(poly.vertices) > 0
    assert len(poly.faces) > 0
