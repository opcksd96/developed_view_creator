"""
バックワード投影エンジン

入力: 正距円筒図法 or メルカトル図法の画像
出力: 幾何多面体/舟型展開図上にテクスチャマッピングされた画像
"""
import numpy as np
import matplotlib.path as mpath
from PIL import Image, ImageDraw

from src.projection.sheet_decorator import decorate_unfolded_sheet
from src.utils.pdf_exporter import save_image_high_quality


class DymaxionProjector:
    """
    変換行列とベクトルを用いて、バックワード投影を実行するクラス。
    極回転（ロドリゲス回転）、グリッド・境界線描画、「のりしろ」の描画、および天地反転機能を備えます。
    """

    def __init__(self, transformations, earth_radius=1.0):
        """
        Args:
            transformations (dict): {face_id: {'rotation_matrix': ..., 'translation_vector': ...}}
            earth_radius (float): 外接球半径
        """
        self.transformations = transformations
        self.earth_radius = earth_radius

    def project(self, im, options, development_data=None):
        """
        入力画像を幾何多面体展開図へ投影し、保存します。

        Args:
            im (PIL.Image): 入力画像 (RGB)
            options (dict): 投影オプション辞書
                - output_image_path (str): 保存先パス
                - projection (str): 'equirectangular' | 'mercator'
                - plot_size_x / plot_size_y (float): 2D座標空間のサイズ
                - dymax_xsize / dymax_ysize (int): 出力ピクセルサイズ
                - plot_area_center_x / plot_area_center_y (float): 2D中心座標
                - bg_color (tuple): 背景色 (R, G, B)
                - draw_border (bool): 境界線を描画するか
                - border_color (tuple): 境界線色 (R, G, B)
                - border_width (int): 境界線幅
                - draw_tabs (bool): のりしろを描画するか
                - tab_width_ratio (float): のりしろ幅の比率
                - direct_rot_matrix (np.ndarray): 3x3 ロドリゲス極回転行列
                - flip_vertical (bool): 天地反転するかどうか
            development_data (dict): 展開図配置データ

        Returns:
            np.ndarray: 出力画像の配列 (H, W, 3)
        """
        output_path = options['output_image_path']
        xsize, ysize = im.size
        projection_type = options.get('projection', 'equirectangular')

        plot_size_x = options.get('plot_size_x', 2.0)
        plot_size_y = options.get('plot_size_y', 2.0)
        dymax_xsize = options.get('dymax_xsize', 2000)
        dymax_ysize = options.get('dymax_ysize', 2000)
        plot_area_center_x = options.get('plot_area_center_x', 0.0)
        plot_area_center_y = options.get('plot_area_center_y', 0.0)

        bg_color = options.get('bg_color', (255, 255, 255))
        bg_rgb = bg_color[:3]

        draw_border = options.get('draw_border', True)
        border_width = options.get('border_width', 2)
        border_color = options.get('border_color', (0, 0, 0, 255))
        draw_tabs = options.get('draw_tabs', False)
        tab_width_ratio = options.get('tab_width_ratio', 0.15)
        suppress_tab_edges = options.get('suppress_tab_edges') or set()
        tab_color = (200, 200, 200, 255)

        # 巨大な入力画像は事前に縮小しておく（サブサンプルの
        # フットプリントを超えて細部が間引かれるのを防ぐ）
        if xsize > 8192:
            im = im.resize((8192, max(1, round(ysize * 8192 / xsize))),
                           Image.LANCZOS)
            xsize, ysize = im.size
        input_array = np.array(im.convert('RGB'))

        # 出力ピクセル ➔ 2D座標平面マッピング
        x_indices = np.arange(dymax_xsize)
        y_indices = np.arange(dymax_ysize)
        xv, yv = np.meshgrid(x_indices, y_indices)

        scale = dymax_xsize / plot_size_x
        plane_x = ((xv - dymax_xsize / 2) / dymax_xsize) * plot_size_x + plot_area_center_x
        # Y軸は数学的に正方向（上向き正）
        plane_y = ((dymax_ysize / 2 - yv) / dymax_ysize) * plot_size_y + plot_area_center_y

        def plane_to_pixel(v):
            px = int((v[0] - plot_area_center_x) * scale + dymax_xsize / 2)
            py = int(dymax_ysize / 2 - (v[1] - plot_area_center_y) * scale)
            return px, py

        # 辺の解析（のりしろを投影面の背面側へ、境界線を前面側へ描画するために事前集計）
        edge_counts_2d = {}
        edge_groups_3d = {}
        if (draw_border or draw_tabs) and development_data:
            def get_2d_key(v1, v2):
                v1 = (round(v1[0], 6), round(v1[1], 6))
                v2 = (round(v2[0], 6), round(v2[1], 6))
                return tuple(sorted((v1, v2)))

            for face_id, face_info in development_data.items():
                coords = face_info['coordinates']
                center_2d = np.array(face_info['center'])
                n = len(coords)
                for i in range(n):
                    v1_id, v1_x, v1_y = coords[i][0], coords[i][1], coords[i][2]
                    v2_id, v2_x, v2_y = coords[(i + 1) % n][0], coords[(i + 1) % n][1], coords[(i + 1) % n][2]
                    v1_2d, v2_2d = (v1_x, v1_y), (v2_x, v2_y)
                    key_2d = get_2d_key(v1_2d, v2_2d)
                    edge_counts_2d[key_2d] = edge_counts_2d.get(key_2d, 0) + 1
                    key_3d = tuple(sorted((int(v1_id), int(v2_id))))
                    if key_3d not in edge_groups_3d:
                        edge_groups_3d[key_3d] = []
                    edge_groups_3d[key_3d].append({
                        'face_id': face_id,
                        'face_info': face_info,
                        'v1_2d': v1_2d,
                        'v2_2d': v2_2d,
                        'center_2d': center_2d,
                        'key_2d': key_2d
                    })

        # 出力バッファを背景色で初期化 (RGBA) し、のりしろを投影面の背面レイヤーへ先に描画
        base_im = Image.new('RGBA', (dymax_xsize, dymax_ysize), (*bg_rgb, 255))
        if draw_tabs and development_data:
            tab_draw = ImageDraw.Draw(base_im)
            drawn_tabs_3d = set()
            for key_3d, occurrences in edge_groups_3d.items():
                for occ in occurrences:
                    if (edge_counts_2d[occ['key_2d']] == 1
                            and key_3d not in drawn_tabs_3d
                            and key_3d not in suppress_tab_edges):
                        finfo = occ['face_info']
                        v1 = np.array(occ['v1_2d'])
                        v2 = np.array(occ['v2_2d'])

                        # 舟型（gore-segment）の場合、片側（右側）にだけ描画して重なりを防ぐ
                        if finfo.get('type') == 'gore-segment':
                            mid_x = (v1[0] + v2[0]) / 2
                            layout_center_x = finfo.get('layout_center_lon', 0) * finfo.get('scale_fact', 1.0)
                            if mid_x < layout_center_x:
                                continue

                        drawn_tabs_3d.add(key_3d)
                        vec = v2 - v1
                        vec_len = np.linalg.norm(vec)
                        if vec_len < 1e-8:
                            continue
                        vec_unit = vec / vec_len
                        mid = (v1 + v2) / 2
                        out_dir = mid - occ['center_2d']
                        normal = np.array([-vec_unit[1], vec_unit[0]])
                        if np.dot(normal, out_dir) < 0:
                            normal = -normal
                        tab_h = vec_len * tab_width_ratio
                        if finfo.get('type') == 'gore-segment':
                            # 舟型はセグメント辺が短く辺長比例ではのりしろが
                            # 潰れてしまうため、舟型の幅を基準にする
                            gore_xs = [c[1] for c in finfo['coordinates']]
                            tab_h = max(tab_h, (max(gore_xs) - min(gore_xs)) * 0.25)
                        tab_taper = min(tab_h * 0.5, vec_len * 0.45)
                        t1 = v1 + normal * tab_h + vec_unit * tab_taper
                        t2 = v2 + normal * tab_h - vec_unit * tab_taper
                        p1_pix = plane_to_pixel(v1)
                        p2_pix = plane_to_pixel(v2)
                        t1_pix = plane_to_pixel(t1)
                        t2_pix = plane_to_pixel(t2)
                        tab_draw.polygon([p1_pix, t1_pix, t2_pix, p2_pix], fill=tab_color, outline=border_color)

        output_image = np.array(base_im)

        print("投影計算を開始します (ベクトル化)...", flush=True)
        progress_cb = options.get('progress_callback')

        def report(pct: int, msg: str):
            if callable(progress_cb):
                try:
                    progress_cb(pct, msg)
                except Exception:
                    pass

        total_faces = max(1, len(self.transformations))
        report(25, f"各面へ投影中... (0/{total_faces}面)")

        for idx, (face_id, trans) in enumerate(self.transformations.items(), start=1):
            print(f"面 {face_id:02d} を処理中...", end='\r', flush=True)
            report(25 + int(55 * idx / total_faces), f"各面へ投影中... ({idx}/{total_faces}面)")

            rot_matrix = np.array(trans['rotation_matrix'])
            trans_vector = np.array(trans['translation_vector'])

            if development_data and face_id in development_data:
                face_coords = development_data[face_id]['coordinates']
                poly_verts = np.array([[c[1], c[2]] for c in face_coords])
            else:
                continue

            # 面の輪郭内のピクセルを判定
            path = mpath.Path(poly_verts)
            points = np.vstack((plane_x.flatten(), plane_y.flatten())).T
            mask = path.contains_points(points).reshape(dymax_ysize, dymax_xsize)

            if not np.any(mask):
                continue

            # アンチエイリアス: 出力ピクセルのフットプリント内を
            # 3x3サブサンプルして平均する。最近傍1点サンプルだと、
            # 入力より出力が小さい場合に夜景の光点のような細部が
            # 間引かれて消えてしまう。
            pix_dx = plot_size_x / dymax_xsize
            pix_dy = plot_size_y / dymax_ysize
            direct_rot_matrix = options.get('direct_rot_matrix')
            acc = None
            for oy in (-1.0 / 3, 0.0, 1.0 / 3):
                for ox in (-1.0 / 3, 0.0, 1.0 / 3):
                    # 2D座標 ➔ 3D単位ベクトル（バックワード投影）
                    p2d_x = plane_x[mask] + ox * pix_dx
                    p2d_y = plane_y[mask] + oy * pix_dy
                    p2d_z = np.zeros_like(p2d_x)
                    p2d_centered = np.stack([p2d_x, p2d_y, p2d_z], axis=-1) - trans_vector
                    p3d = p2d_centered @ rot_matrix
                    norms = np.linalg.norm(p3d, axis=-1, keepdims=True)
                    p3d_unit = p3d / np.where(norms > 0, norms, 1.0)

                    # 極回転 (ロドリゲス回転) が指定されている場合、3Dベクトル空間上で回転を適用
                    if direct_rot_matrix is not None:
                        p3d_unit = p3d_unit @ direct_rot_matrix

                    # 3D単位ベクトル ➔ lat/lon
                    lat = np.degrees(np.arcsin(np.clip(p3d_unit[:, 2], -1.0, 1.0)))
                    lon = np.degrees(np.arctan2(p3d_unit[:, 1], p3d_unit[:, 0]))

                    if projection_type == 'mercator':
                        lat_rad = np.radians(lat)
                        psi = np.log(np.abs(np.tan(np.pi / 4.0 + lat_rad / 2.0) + 1e-12))
                        psi_max = np.pi * ysize / xsize
                        j_coords = (1.0 - psi / psi_max) * (ysize / 2.0)
                    else:
                        # 正距円筒図法: 北が上 (j=0), 南が下 (j=ysize)
                        j_coords = (90.0 - lat) * (ysize / 180.0)

                    i_coords = np.mod((lon + 180.0) * (xsize / 360.0), xsize)

                    j_indices = np.clip(j_coords.astype(int), 0, ysize - 1)
                    i_indices = np.clip(i_coords.astype(int), 0, xsize - 1)

                    colors = input_array[j_indices, i_indices].astype(np.float32)
                    acc = colors if acc is None else acc + colors

            output_image[mask, :3] = np.clip(
                acc / 9.0 + 0.5, 0, 255).astype(np.uint8)
            output_image[mask, 3] = 255

        print("\n計算完了。境界線を描画しています...", flush=True)
        report(82, "境界線を描画中...")

        final_im = Image.fromarray(output_image)
        draw = ImageDraw.Draw(final_im)

        if draw_border and development_data:
            for occurrences in edge_groups_3d.values():
                for occ in occurrences:
                    if edge_counts_2d[occ['key_2d']] == 1:
                        p1_pix = plane_to_pixel(occ['v1_2d'])
                        p2_pix = plane_to_pixel(occ['v2_2d'])
                        draw.line([p1_pix, p2_pix], fill=border_color, width=border_width)

        # 天地（上下）反転オプションの適用
        if options.get('flip_vertical', False):
            print("出力画像の天地（上下）反転を適用しています...", flush=True)
            final_im = final_im.transpose(Image.FLIP_TOP_BOTTOM)

        # 保存前に RGB 変換
        if final_im.mode == 'RGBA':
            final_im = final_im.convert('RGB')

        # シート装飾（タイトル・縮尺・凡例・枠線）
        if options.get('decorate_sheet', False):
            report(90, "シート装飾を適用中...")
            final_im = decorate_unfolded_sheet(
                final_im,
                {
                    'mode': 'globe',
                    'title': options.get('sheet_title', ''),
                    'shape': options.get('shape', 'truncated_icosahedron'),
                    'method': options.get('method', 'canonical'),
                    'face_count': len(development_data) if development_data else len(self.transformations),
                    'offset_lat': options.get('offset_lat', 0.0),
                    'offset_lon': options.get('offset_lon', 0.0),
                    'flip_vertical': options.get('flip_vertical', False),
                    'add_grid': options.get('add_grid', False),
                    'lat_interval': options.get('lat_interval', 10),
                    'lon_interval': options.get('lon_interval', 15),
                    'draw_tabs': draw_tabs,
                    'draw_border': draw_border,
                    'px_per_unit': scale,
                },
            )

        report(96, "画像を保存中...")
        save_image_high_quality(final_im, output_path)
        print(f"保存完了: {output_path}", flush=True)

        return np.array(final_im)
