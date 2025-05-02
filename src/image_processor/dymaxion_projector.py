'''

'''
from sys import stdout
import numpy as np
import matplotlib.pyplot as plt
# from PIL import Image
from .coordinate_converter import lonlat2dymax  # 座標変換モジュールをインポート

def dymax_projection(globe_shape_data, image_processing_data):
    # input_image_path = image_processing_data['input_image_path']
    output_image_path = image_processing_data['output_image_path']
    im = image_processing_data['im']
    xsize = image_processing_data['xsize']
    ysize = image_processing_data['ysize']
    # pixels = image_processing_data['pixels']
    # scale = image_processing_data['scale']
    speedup = image_processing_data['speedup']
    plot_size_x = image_processing_data['plot_size_x']
    plot_size_y = image_processing_data['plot_size_y']
    plot_area_center_x = image_processing_data['plot_area_center_x']
    plot_area_center_y = image_processing_data['plot_area_center_y']
    dymax_xsize = image_processing_data['dymax_xsize']
    dymax_ysize = image_processing_data['dymax_ysize']
    
    # 画像データの変換作業をする。
    x_coords = []
    y_coords = []
    point_colors = []
    for i in range(xsize):
        lon = np.linspace(-180, 180, int(xsize / speedup), endpoint=True)[i]
        if i % 200 == 0:
            print('{:+07.2f} '.format(lon), end='')
            stdout.flush()
        for j in range(ysize):
            lat = np.linspace(90, -90, int(ysize / speedup), endpoint=True)[j]

            newx, newy = lonlat2dymax(globe_shape_data, lon, lat)
            newx_scaled = int(((newx - plot_area_center_x) / plot_size_x) * dymax_xsize + dymax_xsize / 2)
            # newx_scaled = int(((newx + plot_area_center_x) / plot_size_x) * dymax_xsize + dymax_xsize / 2)
            newy_scaled = int(((newy - plot_area_center_y) / plot_size_y) * dymax_ysize + dymax_ysize / 2)
            # newy_scaled = int(((newy + plot_area_center_y) / plot_size_y) * dymax_ysize + dymax_ysize / 2)

            if 0 <= newx_scaled < dymax_xsize and 0 <= newy_scaled < dymax_ysize:
                try:
                    pixel_color = im.getpixel((i % xsize, j % ysize))
                    if im.mode == 'RGB':
                        pixel_color = pixel_color + (255,) # type: ignore
                    elif im.mode == 'L':
                        pixel_color = (pixel_color, pixel_color, pixel_color, 255)

                    x_coords.append(newx_scaled)
                    y_coords.append(newy_scaled)
                    point_colors.append(tuple(pixel_color)) # type: ignore
                except IndexError:
                    print(f'警告: 領域外をプロットしています。({newx_scaled}x{newy_scaled}')

    # 変換後の画像データを表す NumPy 配列を作成 (白色で初期化)
    transformed_image_array = np.ones((dymax_ysize, dymax_xsize, 4), dtype=np.uint8) * 255  
    for x, y, color in zip(x_coords, y_coords, point_colors):
        if 0 <= x < dymax_xsize and 0 <= y < dymax_ysize:
            transformed_image_array[y, x] = color

    # # 画像データを変換し、新しい画像ファイルとして保存

    # transformed_image_array を上下反転(配列が逆順で入ってるから)
    transformed_image_array = np.flipud(transformed_image_array)

    # Figure を作成し、背景を透明に設定、サイズを画像データに合わせる
    fig_image = plt.figure(figsize=(plot_size_x, plot_size_y), frameon=False)  # figsize を transformed_image_array のサイズに合わせる
    fig_image.patch.set_alpha(0)  # Figure の背景を透明に設定

    ax_image = fig_image.add_subplot(111)
    ax_image.axis('off')

    # imshow で画像データを表示
    ax_image.imshow(transformed_image_array, extent=[0, plot_size_x, 0, plot_size_y])  # type: ignore # extent を調整

    # 最終的な画像を表示
    # plt.imshow(transformed_image_array)
    # plt.axis('off') # 軸を非表示にする
    plt.savefig(output_image_path)
    plt.show() # 画像を表示
    
    # ダイマクションの結果を登録する。
    globe_shape_data['image_array'] =transformed_image_array # type: ignore
