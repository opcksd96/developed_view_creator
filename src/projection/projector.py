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
        border_ref_px = float(options.get('border_ref_px') or max(dymax_xsize, dymax_ysize))
        scaled_border_w = max(1, int(round(float(border_width) * (border_ref_px / 3000.0))))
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
        # 極域補填用の代表色（北極: (0, 0), 南極: (width-1, height-1)）
        north_pole_rgb = np.array(
            options.get('north_pole_color', input_array[0, 0]), dtype=np.uint8)[:3]
        south_pole_rgb = np.array(
            options.get('south_pole_color', input_array[-1, -1]), dtype=np.uint8)[:3]

        # ミップマップ（面積平均ピラミッド）。出力ピクセル1個が入力画像の
        # 何ピクセル分を代表するか（フットプリント）に応じて参照レベルを
        # 切り替える。舟型の高緯度や切開線付近のように圧縮が強い場所でも、
        # 細部が間引かれて消えるのではなく平均化されて残る。
        mip_pyramid = [input_array]
        while min(mip_pyramid[-1].shape[:2]) > 64 and len(mip_pyramid) < 9:
            mh, mw = mip_pyramid[-1].shape[:2]
            mip_pyramid.append(np.array(Image.fromarray(mip_pyramid[-1]).resize(
                (max(1, mw // 2), max(1, mh // 2)), Image.BOX)))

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
                        tab_outline = border_color if draw_border else None
                        tab_outline_w = max(1, scaled_border_w // 2)
                        tab_draw.polygon(
                            [p1_pix, t1_pix, t2_pix, p2_pix],
                            fill=tab_color,
                            outline=tab_outline,
                            width=tab_outline_w,
                        )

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

            # 面のバウンディングボックス内だけを処理する
            poly_pix_x = (poly_verts[:, 0] - plot_area_center_x) * scale + dymax_xsize / 2
            poly_pix_y = dymax_ysize / 2 - (poly_verts[:, 1] - plot_area_center_y) * scale
            bx0 = max(0, int(np.floor(poly_pix_x.min())))
            bx1 = min(dymax_xsize, int(np.ceil(poly_pix_x.max())) + 1)
            by0 = max(0, int(np.floor(poly_pix_y.min())))
            by1 = min(dymax_ysize, int(np.ceil(poly_pix_y.max())) + 1)
            if bx1 <= bx0 or by1 <= by0:
                continue
            sub_x = plane_x[by0:by1, bx0:bx1]
            sub_y = plane_y[by0:by1, bx0:bx1]

            path = mpath.Path(poly_verts)
            points = np.vstack((sub_x.flatten(), sub_y.flatten())).T
            mask = path.contains_points(points).reshape(sub_x.shape)
            if not np.any(mask):
                continue

            face_info = development_data[face_id]
            is_gore = face_info.get('type') == 'gore-segment'
            gore_max_lat = float(options.get('gore_max_lat', 85.0))
            if is_gore:
                # 舟型の輪郭は正弦曲線（x ∝ Δlon·cos(lat), y ∝ lat）で
                # 定義されているため、その逆変換で緯度経度を求める。
                # 回転行列による近似投影だと輪郭と食い違い、高緯度や
                # 切開線付近の地形が欠落してしまう。
                scale_fact = float(face_info.get('scale_fact', 2.0 / 180.0))
                center_lon = float(face_info.get(
                    'layout_center_lon', face_info.get('gore_center_lon', 0.0)))
                half_gore_lon = face_info.get('half_lon_span')
                if half_gore_lon is None:
                    # 分割シート等で len(self.transformations) が部分集合になっても
                    # 狂わないよう、ポリゴン頂点幅から半経度幅を推定する
                    poly_width = float(poly_verts[:, 0].max() - poly_verts[:, 0].min())
                    half_gore_lon = (
                        poly_width / (2.0 * scale_fact)
                        if poly_width > 0 and scale_fact > 0 else 15.0)
                else:
                    half_gore_lon = float(half_gore_lon)

                lat = np.clip(sub_y / scale_fact, -90.0, 90.0)
                cos_lat = np.maximum(np.cos(np.radians(lat)), 1e-6)
                # ゴア本来の経度幅（±15°等）を超えた隣接ゴア領域へのサンプリングを遮断
                d_lon = np.clip(
                    (sub_x / scale_fact - center_lon) / cos_lat,
                    -half_gore_lon, half_gore_lon)
                lon = center_lon + d_lon
                direct_rot_matrix = options.get('direct_rot_matrix')
                if direct_rot_matrix is not None:
                    lat_r = np.radians(lat)
                    lon_r = np.radians(lon)
                    p3d_unit = np.stack([
                        np.cos(lat_r) * np.cos(lon_r),
                        np.cos(lat_r) * np.sin(lon_r),
                        np.sin(lat_r)], axis=-1) @ direct_rot_matrix
                    lat = np.degrees(np.arcsin(
                        np.clip(p3d_unit[..., 2], -1.0, 1.0)))
                    lon = np.degrees(np.arctan2(
                        p3d_unit[..., 1], p3d_unit[..., 0]))
            else:
                # 2D座標 ➔ 3D単位ベクトル（バックワード投影）
                p2d = np.stack([sub_x, sub_y, np.zeros_like(sub_x)], axis=-1)
                p3d = (p2d - trans_vector) @ rot_matrix
                norms = np.linalg.norm(p3d, axis=-1, keepdims=True)
                p3d_unit = p3d / np.where(norms > 0, norms, 1.0)

                direct_rot_matrix = options.get('direct_rot_matrix')
                if direct_rot_matrix is not None:
                    p3d_unit = p3d_unit @ direct_rot_matrix

                lat = np.degrees(np.arcsin(np.clip(p3d_unit[..., 2], -1.0, 1.0)))
                lon = np.degrees(np.arctan2(p3d_unit[..., 1], p3d_unit[..., 0]))

            if projection_type == 'mercator':
                lat_rad = np.radians(lat)
                psi = np.log(np.abs(np.tan(np.pi / 4.0 + lat_rad / 2.0) + 1e-12))
                psi_max = np.pi * ysize / xsize
                j_coords = (1.0 - psi / psi_max) * (ysize / 2.0)
            else:
                j_coords = (90.0 - lat) * (ysize / 180.0)
            i_coords = np.mod((lon + 180.0) * (xsize / 360.0), xsize)

            # フットプリント推定: 隣接出力ピクセル間で入力座標が
            # 何ピクセル動くか。圧縮が強い場所ほど大きくなる。
            def _diff_wrap(a, axis):
                d = np.diff(a, axis=axis)
                d = (d + xsize / 2) % xsize - xsize / 2
                pad = [(0, 0), (0, 0)]
                pad[axis] = (0, 1)
                return np.pad(d, pad, mode='edge')

            di_dx = _diff_wrap(i_coords, 1)
            dj_dx = np.pad(np.diff(j_coords, axis=1), ((0, 0), (0, 1)), mode='edge')
            di_dy = _diff_wrap(i_coords, 0)
            dj_dy = np.pad(np.diff(j_coords, axis=0), ((0, 1), (0, 0)), mode='edge')

            # 異方性フィルタリング: フットプリントは圧縮方向にだけ長い
            # 楕円になる。等方ミップだと短軸方向までぼけて小島が海に
            # 溶けて消えるため、長軸方向に複数タップを並べて平均し、
            # ミップレベルは短軸（とタップ間隔）で決める。
            len_x = np.hypot(di_dx, dj_dx)
            len_y = np.hypot(di_dy, dj_dy)
            major_is_x = len_x >= len_y
            major_len = np.maximum(len_x, len_y)
            minor_len = np.minimum(len_x, len_y)
            major_i = np.where(major_is_x, di_dx, di_dy)
            major_j = np.where(major_is_x, dj_dx, dj_dy)
            ntaps = np.clip(
                np.ceil(major_len / np.maximum(minor_len, 1e-6)),
                1, 8).astype(int)
            level_fp = np.maximum(minor_len, major_len / ntaps)
            max_level = len(mip_pyramid) - 1
            levels = np.clip(
                np.round(np.log2(np.maximum(level_fp, 1.0))),
                0, max_level).astype(int)

            # 舟型（gore-segment）はゴア境界や高緯度で隣接領域と混色しやすいため、
            # マルチタップ（最大8タップ）ではなくミップマップ＋バイリニアの1タップに固定する
            if is_gore:
                ntaps = np.ones_like(levels)
                level_fp = minor_len
                levels = np.clip(
                    np.round(np.log2(np.maximum(level_fp, 1.0))),
                    0, max_level).astype(int)

            sub_out = output_image[by0:by1, bx0:bx1]
            if is_gore:
                # 南北緯 gore_max_lat（既定85°）を超える極域はデータ欠損域のため、
                # 白抜きにせず入力画像の北極(0,0) / 南極(width-1,height-1)のピクセル色で補填する
                north_pole_mask = mask & (lat > gore_max_lat)
                south_pole_mask = mask & (lat < -gore_max_lat)
                sample_mask = mask & ~(north_pole_mask | south_pole_mask)
            else:
                north_pole_mask = None
                south_pole_mask = None
                sample_mask = mask

            for level in np.unique(levels[sample_mask]):
                sel = sample_mask & (levels == level)
                if not np.any(sel):
                    continue
                mip = mip_pyramid[level]
                mh, mw = mip.shape[:2]
                shrink = float(2 ** level)
                taps = ntaps[sel]
                step_i = major_i[sel] / taps
                step_j = major_j[sel] / taps
                acc = np.zeros((int(sel.sum()), 3), dtype=np.float32)
                for k in range(8):
                    active = taps > k
                    if not np.any(active):
                        continue
                    off = k - (taps - 1) / 2.0
                    u = (i_coords[sel] + off * step_i) / shrink - 0.5
                    v = (j_coords[sel] + off * step_j) / shrink - 0.5
                    u0 = np.floor(u).astype(int)
                    v0 = np.floor(v).astype(int)
                    fu = (u - u0).astype(np.float32)[:, None]
                    fv = (v - v0).astype(np.float32)[:, None]
                    ua, ub = u0 % mw, (u0 + 1) % mw
                    va = np.clip(v0, 0, mh - 1)
                    vb = np.clip(v0 + 1, 0, mh - 1)
                    colors = (
                        mip[va, ua].astype(np.float32) * (1 - fu) * (1 - fv)
                        + mip[va, ub].astype(np.float32) * fu * (1 - fv)
                        + mip[vb, ua].astype(np.float32) * (1 - fu) * fv
                        + mip[vb, ub].astype(np.float32) * fu * fv)
                    acc[active] += colors[active]
                colors = acc / taps[:, None]
                sub_out[sel, :3] = np.clip(colors + 0.5, 0, 255).astype(np.uint8)
                sub_out[sel, 3] = 255

            if is_gore:
                if np.any(north_pole_mask):
                    sub_out[north_pole_mask, :3] = north_pole_rgb
                    sub_out[north_pole_mask, 3] = 255
                if np.any(south_pole_mask):
                    sub_out[south_pole_mask, :3] = south_pole_rgb
                    sub_out[south_pole_mask, 3] = 255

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
                        draw.line([p1_pix, p2_pix], fill=border_color, width=scaled_border_w)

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
