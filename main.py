"""
このスクリプトでは、切頂二十面体を生成し、その特性を分析します。

関数:
    generate_truncated_icosahedron_core(): 切頂二十面体の頂点と面を生成します。
    calculate_planar_normal_vectors(vertices, polygons): 面の法線ベクトルを計算します。
    calculate_plane_equations_d(vertices, polygons, planar_normal_vectors): 平面方程式のdを計算します。

変数:
    vertices: 頂点の座標リスト。
    faces: 面のリスト。
"""
import shape_generator
import plane_arranger
import image_processor
# import utils

print('hello world')

def main():
    vertices, faces, centers, planar_normal_vectors, plane_equations_d = shape_generator.generate_truncated_icosahedron()

    globe_shape_data = shape_generator.create_globe_shape_data(vertices, faces)

    # ここまで空間座標のお話
    # ここから平面化された頂点座標のお話
    globe_shape_data = plane_arranger.create_developed_view_data(globe_shape_data)

    # ここまで2dの展開した展開図の作成の話
    # ここから画像処理の話
    image_processing_data = image_processor.prepare_image_processing(globe_shape_data)

    image_processor.dymax_projection(globe_shape_data, image_processing_data)

    # メインの処理はここで終了
    image_processor.additional_projection(globe_shape_data, image_processing_data)

if __name__ == "__main__":
    main()
