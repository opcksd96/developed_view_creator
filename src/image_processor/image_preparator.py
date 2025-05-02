'''

'''
from PIL import Image
import numpy as np


def prepare_image_processing(globe_shape_data, 
                            input_image_path='./input/publicdomainq-0021614hdq.jpg.pagespeed.ce.9U8YWjFlYY.jpg',  # 入力画像ファイルのパス
                            output_image_path='./output/output.png',
                            scale=300,
                            speedup=1):  # 出力画像ファイルのパス

    # 展開図の領域を調べる
    x_min, x_max, y_min, y_max = 0, 0, 0, 0
    for i in globe_shape_data['projection_data'].keys():
        for j in globe_shape_data['projection_data'][i]['vertices2d'].keys():
            if globe_shape_data['projection_data'][i]['vertices2d'][j]['x'] < x_min:
                x_min = globe_shape_data['projection_data'][i]['vertices2d'][j]['x']
            if globe_shape_data['projection_data'][i]['vertices2d'][j]['x'] > x_max:
                x_max = globe_shape_data['projection_data'][i]['vertices2d'][j]['x']
            if globe_shape_data['projection_data'][i]['vertices2d'][j]['y'] < y_min:
                y_min = globe_shape_data['projection_data'][i]['vertices2d'][j]['y']
            if globe_shape_data['projection_data'][i]['vertices2d'][j]['y'] > y_max:
                y_max = globe_shape_data['projection_data'][i]['vertices2d'][j]['y']
    # print(x_min, x_max, y_min, y_max)

    # オフセット(余白を加える(必要なかった…))
    # offset = globe_shape_data['constants']['outer_radius_hexagon']

    left_side = x_min #- offset
    right_side = x_max #+ offset
    under_side = y_min #- offset
    upper_side = y_max #+ offset
    # print(left_side, right_side, under_side, upper_side)

    # 最終的な展開図の座標平面上でのサイズ(ただし、球体の半径がrの場合)
    # オフセット(余白を加える(こっちのほうが適切化も？)))
    zooming_factor = 1.1
    plot_size_x = (right_side - left_side) * zooming_factor
    plot_size_y = (upper_side - under_side) * zooming_factor
    # print(plot_size_x, plot_size_y)

    # プロットサイズのアスペクト比
    graphs_aspect_ratio = plot_size_x / plot_size_y
    # print(graphs_aspect_ratio)

    # プロット領域の中心座標
    plot_area_center_x = (left_side + right_side) / 2
    plot_area_center_y = (under_side + upper_side) / 2
    # plot_area_center = (plot_area_center_x, plot_area_center_y)
    # print(plot_area_center)

    # プロット領域内の有効画像データの面積(つまりピクセル数)を計算する。
    # 正五角形の面積
    area_of_pentagon = \
        (1 / 2) * (globe_shape_data['constants']['outer_radius_pentagon'] ** 2) * np.sin(2 * np.pi/5) * 5 * 12
    # area_of_pentagon
    # 正六角形の面積
    area_of_hexagon = \
        (1 / 2) * (globe_shape_data['constants']['outer_radius_hexagon'] ** 2) * np.sin(np.pi/3) * 6 * 20
    # area_of_hexagon

    effective_area = area_of_pentagon + area_of_hexagon
    # print(effective_area)

    # input_image_path = '/content/drive/MyDrive/320.jpg'  # 入力画像ファイルのパス
    # input_image_path = '/content/drive/MyDrive/world.topo.bathy.200411.3x5400x2700.jpg'
    # input_image_path = './input/publicdomainq-0021614hdq.jpg.pagespeed.ce.9U8YWjFlYY.jpg'  # 入力画像ファイルのパス
    # output_image_path = './output/output.png'  # 出力画像ファイルのパス

    # 画像データを変換
    im = Image.open(input_image_path)
    xsize, ysize = im.size
    pixels = xsize * ysize
    # aspect_ratio = xsize / ysize

    # 最終作業の処理情報を出力 
    print('画像情報: ')
    print(f"入力画像サイズ: {im.size}")  # 元の画像サイズを表示
    print(f'ピクセル数: {pixels} px')
    print('-' * 50)
    print('グラフ情報: ')
    print(f'プロット領域のサイズ: ({plot_size_x}, {plot_size_y})')
    print(f'縦横比(アスペクト): {graphs_aspect_ratio}')
    print(f'プロットエリアの面積: ({plot_size_x * plot_size_y})')
    print(f'プロットされるピクセル領域の面積: ({effective_area})')
    r = effective_area / (plot_size_x * plot_size_y)
    print(f'プロットエリアに対する有効ピクセル領域の比: ({r})')
    print(f'プロットエリアの必要ピクセル数: {int(pixels / r)} px')
    required_pixels = int(pixels / r)
    print(f'プロットエリアの必要面積: ({np.sqrt(required_pixels * graphs_aspect_ratio)}, {np.sqrt(required_pixels / graphs_aspect_ratio)})')
    print(f'プロットエリアの中央座標: ({plot_area_center_x}, {plot_area_center_y})')
    print('-' * 50)
    print('出力情報: ')
    if scale > 0:
        dymax_xsize = int(np.sqrt(required_pixels * graphs_aspect_ratio) * (300 / scale))
        dymax_ysize = int(np.sqrt(required_pixels / graphs_aspect_ratio) * (300 / scale))
    elif scale == 0.0:
        print('scaleが0だったので、規定の倍率(scale=300)で、プロジェクションします。')
        dymax_xsize = int(np.sqrt(required_pixels * graphs_aspect_ratio) * (300 / scale))
        dymax_ysize = int(np.sqrt(required_pixels / graphs_aspect_ratio) * (300 / scale))
    else:
        raise ValueError('想定外の値が代入されました。処理を中断します。')        

    print(f"出力画像サイズ: ({dymax_xsize}, {dymax_ysize})")  # 出力画像のサイズを表示
    print(f'出力画像のピクセル数: {dymax_xsize * dymax_ysize} px')
    print(f'出力/入力比: {(dymax_xsize * dymax_ysize) / (pixels)}')

    return {'input_image_path': input_image_path, 
            'output_image_path': output_image_path, 
            'im': im,
            'xsize': xsize,
            'ysize': ysize,
            'pixels': pixels,
            'scale': scale,
            'speedup': speedup,
            'plot_size_x': plot_size_x,
            'plot_size_y': plot_size_y,
            'plot_area_center_x': plot_area_center_x,
            'plot_area_center_y': plot_area_center_y,
            'dymax_xsize': dymax_xsize,
            'dymax_ysize': dymax_ysize
            }
