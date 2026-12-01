"""
画像処理モジュール。
座標変換、データ生成、画像準備、Dymaxion投影、追加投影などの機能を提供します。
"""
from .additional_projector import additional_projection
from .coordinate_converter import lonlat2dymax, lonlat2spherical, spherical2cartesian
from .data_generator import create_meridians_data, create_parallels_data
from .dymaxion_projector import dymax_projection
from .image_preparator import prepare_image_processing
