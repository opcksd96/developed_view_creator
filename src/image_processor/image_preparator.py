'''

'''
import numpy as np
from PIL import Image, ImageDraw


def prepare_image_processing(globe_shape_data, 
                            input_image_path='./input/publicdomainq-0021614hdq.jpg.pagespeed.ce.9U8YWjFlYY.jpg',  # 入力画像ファイルのパス
                            output_image_path='./output/output.png',
                            scale=300,
                            speedup=1,
                            add_grid=False,
                            lat_interval=10,
                            lon_interval=15,
                            grid_color=(200, 200, 200),
                            equator_color=(255, 80, 80),
                            meridian_color=(80, 80, 255),
                            projection='equirectangular',
                            development_data=None,
                            input_image=None):  # 展開図データを追加

    # 展開図の領域を調べる
    x_min, x_max, y_min, y_max = float('inf'), float('-inf'), float('inf'), float('-inf')
    
    if development_data is not None:
        # development_data から境界を計算
        for face_info in development_data.values():
            for v_info in face_info['coordinates']:
                vx, vy = v_info[1], v_info[2]
                if vx < x_min: x_min = vx
                if vx > x_max: x_max = vx
                if vy < y_min: y_min = vy
                if vy > y_max: y_max = vy
    else:
        # 旧来の projection_data から境界を計算
        if not globe_shape_data.projection_data:
            x_min, x_max, y_min, y_max = -1.0, 1.0, -1.0, 1.0
        else:
            for i in globe_shape_data.projection_data.keys():
                for j in globe_shape_data.projection_data[i]['vertices2d'].keys():
                    vx = globe_shape_data.projection_data[i]['vertices2d'][j]['x']
                    vy = globe_shape_data.projection_data[i]['vertices2d'][j]['y']
                    if vx < x_min: x_min = vx
                    if vx > x_max: x_max = vx
                    if vy < y_min: y_min = vy
                    if vy > y_max: y_max = vy
    
    if x_min == float('inf'): # フォールバック
        x_min, x_max, y_min, y_max = -1.0, 1.0, -1.0, 1.0

    left_side = x_min
    right_side = x_max
    under_side = y_min
    upper_side = y_max

    # 最終的な展開図の座標平面上でのサイズ
    zooming_factor = 1.1
    plot_size_x = (right_side - left_side) * zooming_factor
    plot_size_y = (upper_side - under_side) * zooming_factor

    # プロットサイズのアスペクト比
    graphs_aspect_ratio = plot_size_x / plot_size_y

    # プロット領域の中央座標
    plot_area_center_x = (left_side + right_side) / 2
    plot_area_center_y = (under_side + upper_side) / 2

    # プロット領域内の有効画像データの面積を計算する。
    effective_area = 0.0
    if development_data is not None:
        for face_info in development_data.values():
            coords = np.array([[c[1], c[2]] for c in face_info['coordinates']])
            # 2D多角形の面積 (Shoelace formula)
            x_coords = coords[:, 0]
            y_coords = coords[:, 1]
            area = 0.5 * np.abs(np.dot(x_coords, np.roll(y_coords, 1)) - np.dot(y_coords, np.roll(x_coords, 1)))
            effective_area += area
    else:
        # フォールバック: 旧来の定数計算 (一応残す)
        p_r = globe_shape_data.constants.get('outer_radius_pentagon', 0)
        h_r = globe_shape_data.constants.get('outer_radius_hexagon', 0)
        area_of_pentagon = (1 / 2) * (p_r ** 2) * np.sin(2 * np.pi/5) * 5 * 12
        area_of_hexagon = (1 / 2) * (h_r ** 2) * np.sin(np.pi/3) * 6 * 20
        effective_area = area_of_pentagon + area_of_hexagon

    # 画像データを変換
    if input_image is not None:
        im = input_image.convert('RGB')
    else:
        im = Image.open(input_image_path).convert('RGB')
    xsize, ysize = im.size
    # グリッド描画前の元画像から北極・南極の代表色を取得しておく
    north_pole_color = tuple(int(c) for c in im.getpixel((0, 0))[:3])
    south_pole_color = tuple(int(c) for c in im.getpixel((xsize - 1, ysize - 1))[:3])

    if add_grid:
        draw = ImageDraw.Draw(im)
        scale_x = xsize / 360.0
        y_center = ysize / 2.0

        if projection == 'mercator':
            scale_y = xsize / (2.0 * np.pi)
            def lat2y(lat_deg):
                lat_rad = np.radians(lat_deg)
                psi = np.log(np.tan(np.pi/4.0 + lat_rad/2.0))
                return y_center - scale_y * psi
            
            psi_max = np.pi * ysize / xsize
            lat_limit = np.degrees(2.0 * np.arctan(np.exp(psi_max)) - np.pi/2.0)
        else: # equirectangular
            def lat2y(lat_deg):
                return y_center - (lat_deg / 90.0) * y_center
            lat_limit = 90.0

        def lon2x(lon_deg):
            return (lon_deg + 180.0) * scale_x

        # 解像度に応じた繊細なグリッド線幅（従来の極太 width=7 を解消）
        grid_w = max(1, int(round(xsize / 2000.0)))
        major_w = max(1, int(round(xsize / 1200.0)))

        # 経線 (longitude) の描画
        for lon in range(-180, 181, lon_interval):
            x = lon2x(lon)
            width = major_w if lon == 0 else grid_w
            color = meridian_color if lon == 0 else grid_color
            draw.line([(x, 0), (x, ysize)], fill=color, width=width)

        # 緯線 (latitude) の描画
        for lat in range(-90, 91, lat_interval):
            if abs(lat) > lat_limit:
                continue
            y = lat2y(lat)
            width = major_w if lat == 0 else grid_w
            color = equator_color if lat == 0 else grid_color
            draw.line([(0, y), (xsize, y)], fill=color, width=width)

    pixels = xsize * ysize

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
    r = effective_area / (plot_size_x * plot_size_y) if (plot_size_x * plot_size_y) != 0 else 0
    print(f'プロットエリアに対する有効ピクセル領域の比: ({r})')
    
    if r > 0:
        print(f'プロットエリアの必要ピクセル数: {int(pixels / r)} px')
        required_pixels = int(pixels / r)
        print(f'プロットエリアの必要面積: ({np.sqrt(required_pixels * graphs_aspect_ratio)}, {np.sqrt(required_pixels / graphs_aspect_ratio)})')
    else:
        print('有効ピクセル領域の比が0または負のため、ピクセル計算をスキップします。')
        required_pixels = pixels # フォールバック

    print(f'プロットエリアの中央座標: ({plot_area_center_x}, {plot_area_center_y})')
    print('-' * 50)
    print('出力情報: ')
    
    if r > 0:
        if scale > 0:
            dymax_xsize = int(np.sqrt(required_pixels * graphs_aspect_ratio) * (300 / scale))
            dymax_ysize = int(np.sqrt(required_pixels / graphs_aspect_ratio) * (300 / scale))
        elif scale == 0:
            print('scaleが0だったので、規定の倍率(scale=300)で、プロジェクションします。')
            dymax_xsize = int(np.sqrt(required_pixels * graphs_aspect_ratio))
            dymax_ysize = int(np.sqrt(required_pixels / graphs_aspect_ratio))
        else:
            raise ValueError('想定外の値が代入されました。処理を中断します。')
    else:
        # フォールバック値
        dymax_xsize, dymax_ysize = xsize, ysize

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
            'dymax_ysize': dymax_ysize,
            'add_grid': add_grid,
            'projection': projection,
            'north_pole_color': north_pole_color,
            'south_pole_color': south_pole_color,
            }
