"""
ダイマクション投影アプリケーションのエントリーポイント
コマンドライン引数を受け取り、画像処理パイプラインを実行します。
"""
import argparse
import os
import sys

# プロジェクトルートをパスに追加
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(_HERE, "..")))

from src.projection.dymaxion_pipeline import DymaxionPipeline


def parse_color(color_str):
    """
    色指定文字列（例: '255,0,0' や 'red'）をパースします。
    ここではRGBカンマ区切りのみに対応し、それ以外は黒を返します。
    """
    if ',' in color_str:
        try:
            return tuple(map(int, color_str.split(',')))
        except ValueError:
            pass
    # デフォルトの黒
    return (0, 0, 0, 255)


def main():
    parser = argparse.ArgumentParser(description='Dymaxion Projection Generator')
    
    # 基本入出力
    parser.add_argument('--input', '-i', 
                        default='./input/publicdomainq-0021614hdq.jpg.pagespeed.ce.9U8YWjFlYY.jpg', 
                        help='入力となる画像ファイルのパス (default: %(default)s)')
    parser.add_argument('--output', '-o', 
                        default='./output/output.png', 
                        help='出力先となる画像ファイルのパス (default: %(default)s)')
    
    # 形状と描画サイズ
    parser.add_argument('--shape', 
                        choices=['tetrahedron', 'cube', 'octahedron', 'dodecahedron', 'icosahedron', 'truncated_icosahedron'], 
                        default='truncated_icosahedron', 
                        help='投影先の多面体形状 (default: %(default)s)')
    parser.add_argument('--size', '-s', type=int, default=2000, 
                        help='出力画像の基本サイズ（幅ピクセル数） (default: %(default)s)')
    parser.add_argument('--projection', choices=['equirectangular', 'mercator'], 
                        default='equirectangular', 
                        help='入力画像の投影法 (default: %(default)s)')
    
    # 描画オプション
    parser.add_argument('--border-width', type=int, default=2, 
                        help='境界線の太さ (0で描画なし) (default: %(default)s)')
    parser.add_argument('--border-color', default='0,0,0', 
                        help='境界線の色 (R,G,B) (default: %(default)s)')
    parser.add_argument('--no-tabs', action='store_true', 
                        help='のりしろを描画しない')
    parser.add_argument('--bg-color', default='255,255,255', 
                        help='背景色 (R,G,B) (default: %(default)s)')

    args = parser.parse_args()

    # 出力先ディレクトリの確保
    output_dir = os.path.dirname(args.output)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    print(f"--- Dymaxion Projection Flow Started ---")
    print(f"Shape  : {args.shape}")
    print(f"Input  : {args.input}")
    print(f"Output : {args.output}")
    print("-" * 40)

    # パイプラインの初期化
    pipeline = DymaxionPipeline(shape_type=args.shape)
    
    # パイプラインの実行
    pipeline.run(
        input_image_path=args.input,
        output_image_path=args.output,
        projection=args.projection,
        output_size=args.size,
        draw_border=(args.border_width > 0),
        draw_tabs=(not args.no_tabs),
        bg_color=parse_color(args.bg_color)[:3] # 背景はRGB
    )
    
    print("-" * 40)
    print(f"Success! Projected image saved to: {args.output}")


if __name__ == "__main__":
    main()
