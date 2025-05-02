'''
このフォルダには、ほかのファイルの処理に必要な補助関数が入っています。
具体的には、以下の通りです。

cartesian_to_spherical() : 直交座標を球面座標に変換する関数。
cartesian_to_polar() : 直交座標を極座標に変換する関数。
spherical2lonlat() : 球面座標を経度緯度に変換する関数。
set_near_zero_to_zero() : ほぼゼロの値をゼロにする関数。
compute_rotation_matrix() : 回転行列を計算する関数。
compute_translation_vector() : 平行移動ベクトルを計算する関数。
compute_transformation_matrices() : 変換行列を計算する関数。
create_adjacency_data_by_intersection_ordered_revised() : 隣接データを作成する関数。
convert_ndarray_to_list() : NumPy配列をリストに変換する関数。
print_center_coordinates() : 中心座標をフォーマットして表示する関数
print_vertex_indices() : 頂点インデックスをリスト形式で表示する関数
print_coordinates_as_dataframe() : 座標を DataFrame 形式で表示する関数
print_development_data() : development_data[target_face] を表示する関数
'''
import utils.data
import utils.geometry
import utils.info

