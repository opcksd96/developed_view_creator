'''
このファイルには、展開図上に画像イメージのピクセルデータを展開する関数群が入っています。
具体的には、以下の通りです。

lonlat2dymax() : 経度緯度をDymaxion座標に変換する関数。
create_parallels_data() : 経度線を引くデータを作成する関数。
create_meridians_data() : 緯度線を引くデータを作成する関数。
画像読み込み、画像変換、プロット、保存に関する処理。
'''
from .coordinate_converter import   lonlat2spherical, \
                                    spherical2cartesian, \
                                    lonlat2dymax
from .data_generator import create_parallels_data, create_meridians_data
from .image_preparator import prepare_image_processing
from .dymaxion_projector import dymax_projection
from .additional_projector import additional_projection