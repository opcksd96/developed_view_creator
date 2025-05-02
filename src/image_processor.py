'''
このファイルには、展開図上に画像イメージのピクセルデータを展開する関数群が入っています。
具体的には、以下の通りです。

lonlat2dymax() : 経度緯度をDymaxion座標に変換する関数。
create_parallels_data() : 経度線を引くデータを作成する関数。
create_meridians_data() : 緯度線を引くデータを作成する関数。
画像読み込み、画像変換、プロット、保存に関する処理。
'''
from sys import stdout
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
# import japanize_matplotlib  # japanize_matplotlib をインポート

import src.data_loader as data_loader
# import utils


def lonlat2spherical(longitude, latitude):
    '''
    経度、緯度を球面座標に変換する関数

    経度、緯度を、半径1の球面座標(theta, phi)に変換します。
    角度はラジアンで表されます。
    注意: WGS84楕円体上ではありません。

    >>> theta, phi = lonlat2spherical(179, 89)
    >>> 'theta={:.6f}, phi={:.6f}'.format(theta, phi)
    'theta=0.017453, phi=3.124139'
    '''
    theta_deg = 90 - latitude
    phi_deg = longitude
    # print(lon)
    if longitude < 0: 
        phi_deg = longitude + 360
    theta = np.radians(theta_deg)
    phi = np.radians(phi_deg)
    return theta, phi


def spherical2cartesian(r, theta, phi):
    '''
    球面座標を直交座標に変換する関数

    球面座標(r, theta, phi)を直交座標(x, y, z)に変換します。
    入力角度はラジアンで、出力は単位ベクトルとして返されます。

    Note that numba doesn't speed this one up.

    >>> spherical2cartesian(np.pi/2, np.pi)
    (-1.0, 1.2246467991473532e-16, 6.123233995736766e-17)
    '''
    x = r * np.sin(theta) * np.cos(phi)
    y = r * np.sin(theta) * np.sin(phi)
    z = r * np.cos(theta)
    return x, y, z


def lonlat2dymax(globe_shape_data, longitude, latitude):
    """
    経度、緯度をDymaxion投影座標に変換する関数

    経度、緯度を、Dymaxion投影座標(x, y)に変換します。

    Args:
        longitude (float): 経度 (度)
        latitude (float): 緯度 (度)

    Returns:
        tuple: Dymaxion投影座標(x, y)
    """
    # 必要なデータを用意する
    face_data = globe_shape_data['projection_data'].values()
    plane_equation = [_["plane_equation"] for _ in face_data]
    planar_normal_vectors = [[_['a'], _['b'], _['c']] for _ in plane_equation]
    plane_equations_d = [_['d'] for _ in plane_equation]
    rotation_matrices = [_["transformation_matrix"] for _ in face_data]
    translation_vectors = [_["translation_vector"] for _ in face_data]

    theta, phi = lonlat2spherical(longitude, latitude)
    x, y, z = spherical2cartesian(globe_shape_data['constants']['earth_radius'], theta, phi)
    point = [x, y, z]
    face_distances = [0] * 32  # face_distances を初期化
    for k in range(32):
        face_distances[k] = -plane_equations_d[k] / np.dot(planar_normal_vectors[k], point)
    # print(face_distances)
    # print([p for p in face_distances if p > 0])
    face_index = face_distances.index(min([_ for _ in face_distances if _ > 0]))
    # face_index = face_distances.index(min([abs(p) for p in face_distances]))
    # Point
    
    # transformed_face = (original_face @ A.T) + X
    dest_point = (point @ rotation_matrices[face_index].T) + translation_vectors[face_index]

    return dest_point[:-1]

def create_parallels_data(globe_shape_data, longitude_step=15, latitude_points=3600):
    """
    経度線を引くデータを作成する関数

    Args:
        earth_radius (float): 地球の半径
        longitude_step (int, optional): 経度のステップ (度). Defaults to 15.
        latitude_points (int, optional): 緯度の点数. Defaults to 3600.

    Returns:
        np.ndarray: 経度線のデータ
    """
    # 必要なデータを用意する
    face_data = globe_shape_data['projection_data'].values()
    plane_equation = [_["plane_equation"] for _ in face_data]
    planar_normal_vectors = [[_['a'], _['b'], _['c']] for _ in plane_equation]
    plane_equations_d = [_['d'] for _ in plane_equation]
    rotation_matrices = [_["transformation_matrix"] for _ in face_data]
    translation_vectors = [_["translation_vector"] for _ in face_data]
    
    # 緯度と経度の線をうつ座標の配列
    longitudes = np.linspace(-180, 180, longitude_step)
    latitudes = np.linspace(-90, 90, latitude_points)
    parallels = []

    for longitude in longitudes:
        for latitude in latitudes:
            theta, phi = lonlat2spherical(longitude, latitude)
            x, y, z = spherical2cartesian(globe_shape_data['constants']['earth_radius'], theta, phi)
            spherical_point = [x, y, z]

            face_distances = [0] * 32
            for current_face_index in range(32):  # face_index を current_face_index に変更
                
                face_distances[current_face_index] = -plane_equations_d[current_face_index] / np.dot(planar_normal_vectors[current_face_index], spherical_point)

            face_index = face_distances.index(min([distance for distance in face_distances if distance > 0]))
            transformed_point = (spherical_point @ rotation_matrices[face_index].T) + translation_vectors[face_index]
            parallels.append(transformed_point[:-1])

    return np.array(parallels)


def create_meridians_data(globe_shape_data, latitude_step=20, longitude_points=3600):
    """
    緯度線を引くデータを作成する関数

    Args:
        earth_radius (float): 地球の半径
        latitude_step (int, optional): 緯度のステップ (度). Defaults to 20.
        longitude_points (int, optional): 経度の点数. Defaults to 3600.

    Returns:
        np.ndarray: 緯度線のデータ
    """
    # 必要なデータを用意する
    face_data = globe_shape_data['projection_data'].values()
    plane_equation = [_["plane_equation"] for _ in face_data]
    planar_normal_vectors = [[_['a'], _['b'], _['c']] for _ in plane_equation]
    plane_equations_d = [_['d'] for _ in plane_equation]
    rotation_matrices = [_["transformation_matrix"] for _ in face_data]
    translation_vectors = [_["translation_vector"] for _ in face_data]
    
    longitudes = np.linspace(-180, 180, longitude_points)
    latitudes = np.linspace(-90, 90, latitude_step)
    meridians = []

    for longitude in longitudes:
        for latitude in latitudes:
            theta, phi = lonlat2spherical(longitude, latitude)
            x, y, z = spherical2cartesian(globe_shape_data['constants']['earth_radius'], theta, phi)
            spherical_point = [x, y, z]

            face_distances = [0] * 32
            for current_face_index in range(32):  # face_index を current_face_index に変更
                face_distances[current_face_index] = -plane_equations_d[current_face_index] / np.dot(planar_normal_vectors[current_face_index], spherical_point)

            face_index = face_distances.index(min([distance for distance in face_distances if distance > 0]))
            transformed_point = (spherical_point @ rotation_matrices[face_index].T) + translation_vectors[face_index]
            meridians.append(transformed_point[:-1])

    return np.array(meridians)


def prepare_image_processing(globe_shape_data):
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
    input_image_path = './input/publicdomainq-0021614hdq.jpg.pagespeed.ce.9U8YWjFlYY.jpg'  # 入力画像ファイルのパス
    output_image_path = './output/output.png'  # 出力画像ファイルのパス

    scale=300
    speedup=1

    # 画像データを変換
    im = Image.open(input_image_path)
    xsize, ysize = im.size
    pixels = xsize * ysize
    # aspect_ratio = xsize / ysize

    # dymax_xsize = int(np.sqrt(pixels * graphs_aspect_ratio))
    # dymax_ysize = int(np.sqrt(pixels / graphs_aspect_ratio))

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
    dymax_xsize = int(np.sqrt(required_pixels * graphs_aspect_ratio))
    dymax_ysize = int(np.sqrt(required_pixels / graphs_aspect_ratio))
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


def additional_projection(globe_shape_data, image_processing_data):
    # おまけ: 境界線と緯度、経度だけの展開図を出力する。
    # input_image_path = image_processing_data['input_image_path']
    # output_image_path = image_processing_data['output_image_path']
    # im = image_processing_data['im']
    # xsize = image_processing_data['xsize']
    # ysize = image_processing_data['ysize']
    # pixels = image_processing_data['pixels']
    # scale = image_processing_data['scale']
    # speedup = image_processing_data['speedup']
    plot_size_x = image_processing_data['plot_size_x']
    plot_size_y = image_processing_data['plot_size_y']
    plot_area_center_x = image_processing_data['plot_area_center_x']
    plot_area_center_y = image_processing_data['plot_area_center_y']
    dymax_xsize = image_processing_data['dymax_xsize']
    dymax_ysize = image_processing_data['dymax_ysize']
    
    # 境界線データの準備
    closed_coordinates_list = []
    for face_index, coordinates_data in globe_shape_data['projection_data'].items():
        vertices2d = coordinates_data['vertices2d']

        # [[vertices2d[i]['x'], vertices2d[i]['y']] for i in vertices2d.keys()]
        # display((int(_), value['x'], value['y']))
        for vertex_index, value in vertices2d.items():
            # print(f'{vertex_index=}')
            # print(f'{value=}')
            coordinates = np.array([[int(vertex_index), value['x'], value['y']] for vertex_index, value in vertices2d.items()]) 

        # print(f'{coordinates=}')
        # 座標データを実プロット領域の座標に変換したデータの格納領域を初期化する
        coordinates_transformed = np.zeros_like(coordinates) # type: ignore

        # 境界線をプロットするための座標データを実プロット領域の座標に変換する
        # print(f'{(coordinates[:, 1] + plot_area_center_x)=}')
        coordinates_transformed[:, 1] = (coordinates[:, 1] + plot_area_center_x) / plot_size_x * dymax_xsize + dymax_xsize / 2 # type: ignore
        coordinates_transformed[:, 2] = (coordinates[:, 2] + plot_area_center_y) / plot_size_y * dymax_ysize # type: ignore

        # 多角形を閉じるために最初の点を最後に追加
        closed_coordinates = np.vstack([coordinates_transformed, coordinates_transformed[0]])
        closed_coordinates_list.append(closed_coordinates)

    # 経線と緯線のデータを作成
    parallels_np = create_parallels_data(globe_shape_data)
    meridians_np = create_meridians_data(globe_shape_data)

    # parallels_np_n, meridians_np_nの実プロット領域に変換したデータを入れる変数を初期化
    parallels_transformed = np.zeros_like(parallels_np)
    meridians_transformed = np.zeros_like(meridians_np)

    # 緯度線を実際のプロット領域上の座標に変換する
    parallels_transformed[:, 0] = (parallels_np[:, 0] + plot_area_center_x) / plot_size_x * dymax_xsize + dymax_xsize / 2
    parallels_transformed[:, 1] = (parallels_np[:, 1] + plot_area_center_y) / plot_size_y * dymax_ysize

    # 経度線を実際のプロット領域上の座標に変換する
    meridians_transformed[:, 0] = (meridians_np[:, 0] + plot_area_center_x) / plot_size_x * dymax_xsize + dymax_xsize / 2
    meridians_transformed[:, 1] = (meridians_np[:, 1] + plot_area_center_y) / plot_size_y * dymax_ysize

    # 経線、緯線、境界線をプロットする Figure を作成
    # fig_plot = plt.figure(figsize=(plot_size_x, plot_size_y), frameon=False, facecolor='none')  # facecolor='none' を追加
    fig_plot = plt.figure(frameon=False, facecolor='none')  # facecolor='none' を追加
    fig_plot.patch.set_alpha(0)  # type: ignore # Figure の背景を透明に設定

    # axオブジェクトax_plotを作成
    ax_plot = fig_plot.add_subplot(111)
    # ax_plot.axis('off')

    # 境界線をプロット (zorder を 3 に変更)
    for closed_coordinates in closed_coordinates_list:
        ax_plot.plot(closed_coordinates[:, 1], closed_coordinates[:, 2], c='black')

    # 変換後の座標を使用して、経線、緯線をプロット
    ax_plot.plot(parallels_transformed[:, 0], parallels_transformed[:, 1], ',', c='red')
    ax_plot.plot(meridians_transformed[:, 0], meridians_transformed[:, 1], ',', c='blue')

    # 最終的な画像を表示
    # plt.axis('off') # 軸を非表示にする
    plt.savefig('omake.png') # 画像を保存 その2
    plt.show() # 画像を表示

    # 緯度線と、経度線のデータを登録する。
    globe_shape_data['parallels'] = parallels_np # type: ignore
    globe_shape_data['meridians'] = meridians_np # type: ignore

    # load_data_from_pickle 関数を使用してデータを読み込む
    data_loader.save_data_to_pickle(globe_shape_data, "globe_shape_data.pickle", use_google_drive=False)
    # globe_shape_data = load_data_from_pickle('globe_shape_data.pickle', use_google_drive=False)
    print('完成しました')
