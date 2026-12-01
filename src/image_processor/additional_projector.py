'''

'''
import matplotlib.pyplot as plt
import numpy as np

from src.utils import data_loader as data_loader

from .data_generator import (  # データ生成モジュールをインポート
    create_meridians_data,
    create_parallels_data,
)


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
    for face_index, coordinates_data in globe_shape_data.projection_data.items():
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
    meridians_np = create_meridians_data(globe_shape_data)
    parallels_np = create_parallels_data(globe_shape_data)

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
    plt.savefig('./output/omake.png') # 画像を保存 その2
    plt.show() # 画像を表示

    # 緯度線と、経度線のデータを登録する。
    globe_shape_data.parallels = parallels_np # type: ignore
    globe_shape_data.meridians = meridians_np # type: ignore

    # load_data_from_pickle 関数を使用してデータを読み込む
    data_loader.save_data_to_pickle(globe_shape_data, "./output/globe_shape_data.pickle", use_google_drive=False)
    # globe_shape_data = load_data_from_pickle('globe_shape_data.pickle', use_google_drive=False)
    print('完成しました')
