"""
画像処理モジュール。
座標変換、データ生成、画像準備、Dymaxion投影、追加投影などの機能を提供します。
"""
from .coordinate_converter import   lonlat2spherical, \
                                    spherical2cartesian, \
                                    lonlat2dymax
from .data_generator import create_parallels_data, create_meridians_data
from .image_preparator import prepare_image_processing
from .dymaxion_projector import dymax_projection
from .additional_projector import additional_projection