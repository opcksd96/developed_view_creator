"""
このスクリプトは、切頂二十面体（truncated icosahedron）の生成から画像処理までの
一連の流れを制御します。
まず、切頂二十面体の3Dモデルを生成し、その形状を平面上に展開した後、Dymax投影などの
画像処理技術を用いて視覚的に表現します。
このスクリプトは、幾何学的な形状の可視化と画像処理のパイプラインを示すことを
目的としています。

関数:
    main(): スクリプト全体の実行制御を行います。
            切頂二十面体の生成、平面展開、画像処理を順に呼び出します。
    shape_generator.generate_truncated_icosahedron():
            切頂二十面体の頂点座標と面情報を生成します。
    plane_arranger.create_developed_view_data():
            3D形状を2次元の展開図データに変換します。
    image_processor.prepare_image_processing():
            画像処理の前準備を行います。
    image_processor.dymax_projection():
            Dymax投影法を用いて画像を生成します。
    image_processor.additional_projection():
            追加の画像処理を行い、最終的な画像を完成させます。

変数:
    vertices: 頂点の座標リスト。shape_generator.generate_truncated_icosahedron()
        で生成されます。
    faces: 面のリスト。shape_generator.generate_truncated_icosahedron()で生成されます。
    globe_shape_data: 3D形状データを格納するオブジェクト。各処理ステップで更新されます。
    image_processing_data: 画像処理に必要なデータを格納するオブジェクト。
"""
import argparse

import shape_generator
import plane_arranger
import image_processor
# import utils
# from globe_shape_data import GlobeShapeData

print('hello world')

def main():
    parser = argparse.ArgumentParser(description='画像処理スクリプト')
    parser.add_argument('input', help='入力となる画像ファイルのパス')
    parser.add_argument('output', help='出力先となる画像ファイルのパス')
    parser.add_argument('scale', help='プロジェクションの精度')
    parser.add_argument('speedup', help='プロジェクション時のスキップ量')
    
    args = parser.parse_args()
    input_image_path = args.input
    output_image_path = args.output
    scale = int(args.scale)
    speedup = int(args.speedup)
    
    
    # 切頂二十面体の頂点と面のデータと、その属性のリストを作成します。
    vertices, faces = shape_generator.generate_truncated_icosahedron()

    # この処理で行われたデータ処理を蓄積する辞書を作成します。
    globe_shape_data = shape_generator.create_globe_shape_data(vertices, faces)
    

    # ここまで空間座標のお話
    # ここから平面化された頂点座標のお話
    # 展開図面を計算して、各情報を更新します。(vertices2d, center2dなど)
    globe_shape_data = plane_arranger.create_developed_view_data(globe_shape_data)

    # ここまで2dの展開した展開図の作成の話
    # ここから画像処理の話
    # 展開図面上にプロジェクションする画像データを作成します。
    image_processing_data = \
        image_processor.prepare_image_processing(globe_shape_data, 
                                                 input_image_path, 
                                                 output_image_path,
                                                 scale,
                                                 speedup)

    # Dymax投影法で、展開図面上に画像のピクセルデータをプロジェクションします。
    image_processor.dymax_projection(globe_shape_data, image_processing_data)

    # メインの処理はここで終了
    # おまけで、多面体の境界線と、経度緯度線をプロットした図面を保存します。
    image_processor.additional_projection(globe_shape_data, image_processing_data)

if __name__ == "__main__":
    main()

    # GlobeShapeData を使って処理するようにする。(願望…)
