import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np

from src.globe_shape_data.globe_shape_data import GlobeShapeData
from src.image_processor.image_preparator import prepare_image_processing


def test_prepare_image_processing_init():
    # ダミーデータ
    vertices = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
    faces = [[0, 1, 2]]
    globe_shape_data = GlobeShapeData(vertices, faces)
    
    # テスト対象の実行（画像パスは適当なダミー）
    data = prepare_image_processing(globe_shape_data, 'dummy.jpg', 'output.jpg', 100, 0)
    
    assert data is not None
    assert 'im' in data
