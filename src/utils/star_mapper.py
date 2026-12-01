import numpy as np
from PIL import Image, ImageDraw, ImageFont


def rotate_equirectangular_image(im, offset_lat, offset_lon):
    """
    Equirectangular画像を3D回転させます。
    """
    w, h = im.size
    theta = np.radians(offset_lat)
    phi   = np.radians(offset_lon)
    
    Ry = np.array([
        [np.cos(theta),  0, np.sin(theta)],
        [0,              1, 0            ],
        [-np.sin(theta), 0, np.cos(theta)]
    ])
    Rz = np.array([
        [np.cos(phi), -np.sin(phi), 0],
        [np.sin(phi),  np.cos(phi), 0],
        [0,            0,           1]
    ])
    R = Rz @ Ry
    
    lons = np.linspace(-180, 180, w)
    lats = np.linspace(90, -90, h)
    lon_grid, lat_grid = np.meshgrid(lons, lats)
    lon_rad = np.radians(lon_grid)
    lat_rad = np.radians(lat_grid)
    
    x = np.cos(lat_rad) * np.cos(lon_rad)
    y = np.cos(lat_rad) * np.sin(lon_rad)
    z = np.sin(lat_rad)
    
    p3d = np.stack([x, y, z], axis=-1)
    p3d_orig = p3d @ R.T # 逆回転
    
    lat_orig = np.degrees(np.arcsin(np.clip(p3d_orig[:, :, 2], -1.0, 1.0)))
    lon_orig = np.degrees(np.arctan2(p3d_orig[:, :, 1], p3d_orig[:, :, 0]))
    
    j_idx = np.clip(((90.0 - lat_orig) * (h / 180.0)).astype(int), 0, h - 1)
    i_idx = np.clip((np.mod((lon_orig + 180.0) * (w / 360.0), w)).astype(int), 0, w - 1)
    
    img_array = np.array(im)
    rotated_im = Image.fromarray(img_array[j_idx, i_idx])
    return rotated_im

def generate_equirectangular_star_map(stars, const_lines, options, width=4000, height=2000):
    bg_color = (255, 255, 255) if options.get('star_chart') else (0, 0, 0)
    im = Image.new('RGB', (width, height), bg_color)
    draw = ImageDraw.Draw(im)
    
    star_color = (0, 0, 0) if options.get('star_chart') else (255, 255, 255)
    line_color = (128, 128, 128) if options.get('star_chart') else (0, 255, 255)
    
    # 1. 星座線を先に描画 (線の背景への馴染みを考慮)
    if const_lines:
        print("--- Drawing constellation lines to equirectangular map ---", flush=True)
        from src.utils.constellation_names import normalize_constellation_set
        allowed_consts = normalize_constellation_set(options.get('filter_constellations'))
        
        for item in const_lines:
            # item は (name, v1, v2) または (v1, v2)
            if len(item) == 3:
                name, v1, v2 = item
                if allowed_consts is not None and name.strip().lower() not in allowed_consts:
                    continue
            else:
                v1, v2 = item
                
            # 大円航路を補間して描画
            num_steps = 50
            points_3d = []
            for t in np.linspace(0, 1, num_steps):
                p = (1-t)*v1 + t*v2
                norm = np.linalg.norm(p)
                if norm > 0:
                    p /= norm
                    points_3d.append(p)
            
            # 各点を2D画像座標に変換
            pts_2d = []
            for p3d in points_3d:
                lat = np.degrees(np.arcsin(np.clip(p3d[2], -1.0, 1.0)))
                lon_orig = np.degrees(np.arctan2(p3d[1], p3d[0]))
                # RA を計算 (0~360)
                ra = lon_orig if lon_orig >= 0 else lon_orig + 360
                
                # 内側から見上げた視点 (RAが増えると左へ移動 = 経度が減少)
                # RA 180 を中心 (lon 0) にする
                lon = 180.0 - ra
                
                j = (90.0 - lat) * (height / 180.0)
                i = ((lon + 180.0) * (width / 360.0)) % width
                pts_2d.append((i, j))
                
            # 線が画面の左右端をまたぐ場合の分断処理
            for k in range(len(pts_2d) - 1):
                x1, y1 = pts_2d[k]
                x2, y2 = pts_2d[k+1]
                # x座標の差が幅の半分以上なら端をまたいだと判定
                if abs(x1 - x2) > width / 2:
                    continue
                draw.line([(x1, y1), (x2, y2)], fill=line_color, width=2)
                
    # 2. 星の描画
    print(f"--- Drawing {len(stars)} stars to equirectangular map ---", flush=True)
    font_paths = [
        "C:\\Windows\\Fonts\\msgothic.ttc",
        "C:\\Windows\\Fonts\\meiryo.ttc",
        "C:\\Windows\\Fonts\\BIZ-UDGothicR.ttc"
    ]
    font = None
    if options.get('show_names'):
        for fp in font_paths:
            try:
                font = ImageFont.truetype(fp, 18)
                break
            except:
                continue

    name_limit = options.get('name_limit', 1.5)
    from src.utils.star_names import STAR_NAME_MAP, get_star_name

    for star in stars:
        # プリセットのみモードの場合は、ハイライト対象以外をスキップ
        if options.get('only_preset') and options.get('highlight_stars'):
            if star['id'] not in options['highlight_stars']:
                continue
                
        ra = star['ra']
        dec = star['dec']
        mag = star['mag']
        
        # 内側から見上げた視点 (RAが増えると左へ移動 = 経度が減少)
        # RA 180 を中心 (lon 0) にする
        lon = 180.0 - ra
        lat = dec
        
        j = (90.0 - lat) * (height / 180.0)
        i = ((lon + 180.0) * (width / 360.0)) % width
        
        # 半根の計算（解像度に合わせる）
        radius = max(2, int(8 - 1.5 * (mag - 1.0)))
        
        draw.ellipse([i - radius, j - radius, i + radius, j + radius], fill=star_color)
        
        # 名前表示（出力側と同じく有名恒星マップ登録星またはハイライト星に限定）
        is_highlight = bool(options.get('highlight_stars') and star['id'] in options['highlight_stars'])
        show_this_name = is_highlight or (
            options.get('show_names') and star['id'] in STAR_NAME_MAP
        )
        if show_this_name:
            name = get_star_name(star['id'], fallback_hip=is_highlight)
            if name:
                draw.text((i + radius + 4, j - radius - 16), name, fill=star_color, font=font)
                
    return im

def draw_labels_and_highlights(im, stars, options):
    from PIL import ImageDraw, ImageFont
    draw = ImageDraw.Draw(im)
    width, height = im.size
    
    font_paths = [
        "C:\\Windows\\Fonts\\msgothic.ttc",
        "C:\\Windows\\Fonts\\meiryo.ttc",
        "C:\\Windows\\Fonts\\BIZ-UDGothicR.ttc"
    ]
    font = None
    for fp in font_paths:
        try:
            font = ImageFont.truetype(fp, 18)
            break
        except:
            continue
            
    highlight_stars = options.get('highlight_stars', [])
    show_names = options.get('show_names', False)
    name_limit = options.get('name_limit', 1.5)
    
    from src.utils.star_names import get_star_name
    
    for star in stars:
        # 必要な星（ハイライト対象、または名前表示対象）のみ処理
        is_highlight = star['id'] in highlight_stars
        is_name_target = show_names and star['mag'] <= name_limit
        
        if not is_highlight and not is_name_target:
            continue
            
        ra = star['ra']
        dec = star['dec']
        mag = star['mag']
        
        # 内側から見上げた視点 (RA 180 = lon 0)
        lon = 180.0 - ra
        lat = dec
        
        j = (90.0 - lat) * (height / 180.0)
        i = ((lon + 180.0) * (width / 360.0)) % width
        
        # ハイライト用の円（目立たせるために赤色）
        if is_highlight:
            radius = max(5, int(12 - 1.5 * (mag - 1.0)))
            draw.ellipse([i - radius, j - radius, i + radius, j + radius], outline=(255, 0, 0), width=3)
            
        # 名前表示
        if is_name_target or is_highlight:
            name = get_star_name(star['id'])
            if name:
                # 視認性の高い紺色で描画
                draw.text((i + 8, j - 22), name, fill=(0, 0, 128), font=font)
    
    return im


def _load_preview_font(size: int):
    for fp in [
        "C:\\Windows\\Fonts\\meiryo.ttc",
        "C:\\Windows\\Fonts\\BIZ-UDGothicR.ttc",
        "C:\\Windows\\Fonts\\msgothic.ttc",
    ]:
        try:
            return ImageFont.truetype(fp, size)
        except Exception:
            continue
    return ImageFont.load_default()


def generate_vector_star_preview(stars, const_lines, options, width=1000, height=500):
    """
    Plan C: ベクタ直接投影によるプレビュー生成。
    ラスタ再サンプリングを行わず、各星の(RA,Dec)座標に直接回転行列を適用する。
    解像度・緯度依存の拡大率問題を根本的に解決する。
    """
    from src.utils.constellation_names import (
        compute_constellation_centers,
        normalize_constellation_set,
    )
    from src.utils.star_names import STAR_NAME_MAP, get_star_name

    offset_lat = options.get('offset_lat', 0.0)
    offset_lon = options.get('offset_lon', 0.0)
    mag_limit = options.get('mag_limit', 2.5)
    show_names = bool(options.get('show_names', False))
    show_constellation_names = bool(options.get('show_constellation_names', False))
    only_preset = bool(options.get('only_preset', False))
    add_grid = bool(options.get('add_grid', False))
    lat_interval = max(1, int(options.get('lat_interval', 10)))
    lon_interval = max(1, int(options.get('lon_interval', 15)))
    highlight_stars = set(options.get('highlight_stars') or [])
    allowed_consts = options.get('filter_constellations')
    allowed_norm = normalize_constellation_set(allowed_consts)

    # ── 回転行列の構築 ──────────────────────────────────────
    # 「offset_lat, offset_lon の地点が中央に来る」ような変換
    # 星の座標を内部座標系 (lon=180-RA) に変換後、3Dで回転する
    theta = np.radians(offset_lat)   # 緯度回転 (仰角)
    phi   = np.radians(offset_lon)   # 経度回転 (方位)

    Ry = np.array([
        [np.cos(theta),  0, np.sin(theta)],
        [0,              1, 0            ],
        [-np.sin(theta), 0, np.cos(theta)]
    ])
    Rz = np.array([
        [np.cos(phi), -np.sin(phi), 0],
        [np.sin(phi),  np.cos(phi), 0],
        [0,            0,           1]
    ])
    R = Rz @ Ry  # 合成回転

    # ── 出力画像の作成 ─────────────────────────────────────
    im   = Image.new('RGB', (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(im)

    # ── ヘルパ関数 ─────────────────────────────────────────
    def project_lon_lat(lon_deg, lat_deg):
        """内部座標系 (lon, lat) → 3D回転 → ピクセル座標 (i, j)"""
        lr = np.radians(lon_deg)
        pr = np.radians(lat_deg)
        x = np.cos(pr) * np.cos(lr)
        y = np.cos(pr) * np.sin(lr)
        z = np.sin(pr)
        v   = R @ np.array([x, y, z])
        lat_new = np.degrees(np.arcsin(np.clip(v[2], -1.0, 1.0)))
        lon_new = np.degrees(np.arctan2(v[1], v[0]))
        i = ((lon_new + 180.0) / 360.0) * width
        j = ((90.0 - lat_new) / 180.0) * height
        return i, j

    def project_ra_vec(v_ra):
        """RA/Dec直交3Dベクトル → 内部座標系 (lon=180-RA, lat=Dec) → ピクセル座標"""
        v_arr = np.asarray(v_ra, dtype=float)
        norm = np.linalg.norm(v_arr)
        if norm > 1e-10:
            v_arr = v_arr / norm
        ra_raw = np.degrees(np.arctan2(v_arr[1], v_arr[0])) % 360.0
        dec_raw = np.degrees(np.arcsin(np.clip(v_arr[2], -1.0, 1.0)))
        return project_lon_lat(180.0 - ra_raw, dec_raw)

    def safe_line(pts, line_color, line_w):
        """ラップアラウンドをまたぐ線分を除外してセグメントを描画"""
        for k in range(len(pts) - 1):
            if abs(pts[k][0] - pts[k+1][0]) < width * 0.5:
                draw.line([pts[k], pts[k+1]], fill=line_color, width=line_w)

    # ── グリッド ───────────────────────────────────────────
    if add_grid:
        N = 180  # 大円の補間点数
        
        # 緯線
        for lat_g in range(-90, 91, lat_interval):
            c = (200, 80, 80) if lat_g == 0 else (180, 180, 180)
            lw = 2 if lat_g == 0 else 1
            pts = [project_lon_lat(lo, lat_g) for lo in np.linspace(-180, 180, N)]
            safe_line(pts, c, lw)

        # 経線
        for lon_g in range(-180, 181, lon_interval):
            c = (80, 80, 200) if lon_g == 0 else (180, 180, 180)
            lw = 2 if lon_g == 0 else 1
            pts = [project_lon_lat(lon_g, la) for la in np.linspace(-90, 90, N)]
            safe_line(pts, c, lw)

    # ── 星座線（3Dベクトルをそのまま回転）────────────────────
    if const_lines:
        const_color = (150, 200, 255)
        for item in const_lines:
            if len(item) == 3:
                name, v1, v2 = item
                if allowed_norm is not None and name.strip().lower() not in allowed_norm:
                    continue
            else:
                v1, v2 = item

            # 大円を補間してスムーズな弧を描く
            pts = []
            for t in np.linspace(0, 1, 40):
                p_ra = (1 - t) * np.asarray(v1) + t * np.asarray(v2)
                norm = np.linalg.norm(p_ra)
                if norm > 0:
                    pts.append(project_ra_vec(p_ra / norm))
            safe_line(pts, const_color, 1)

    # ── 星本体 ─────────────────────────────────────────────
    star_color = (0, 0, 0)
    label_candidates = []
    preview_scale = width / 1000.0

    for star in stars:
        is_highlight = star['id'] in highlight_stars
        if only_preset and highlight_stars and not is_highlight:
            continue
        if not is_highlight and star['mag'] > mag_limit:
            continue

        ra  = star['ra']
        dec = star['dec']
        mag = star['mag']

        # 内部座標 (lon = 180 - RA)
        lon_int = 180.0 - ra
        i, j = project_lon_lat(lon_int, dec)

        if -20 <= i <= width + 20 and -20 <= j <= height + 20:
            # 1000x500プレビュー上で星点が過大にならないよう等級に応じた控えめな半径を設定
            radius = max(0.8 * preview_scale, min(4.0 * preview_scale, (3.2 - 0.55 * mag) * preview_scale))
            draw.ellipse([i - radius, j - radius, i + radius, j + radius],
                         fill=star_color)

            if is_highlight:
                r2 = max(4.0 * preview_scale, radius + 2.2 * preview_scale)
                ring_w = max(1, int(round(1.5 * preview_scale)))
                draw.ellipse([i - r2, j - r2, i + r2, j + r2],
                             outline=(220, 30, 30), width=ring_w)

            # 出力側(VectorStarProjector)と同様、有名恒星(STAR_NAME_MAP登録星)または
            # ハイライト星のみ名前候補に追加し、HIP番号の氾濫を防ぐ
            if is_highlight or (show_names and star['id'] in STAR_NAME_MAP):
                name = get_star_name(star['id'], fallback_hip=is_highlight)
                if name:
                    label_candidates.append((mag, is_highlight, i, j, radius, name))

    # ── 重なり回避付きラベル描画（恒星名 → 星座名の順で配置） ──
    placed_boxes = []

    def overlaps(box):
        x0, y0, x1, y1 = box
        if x0 < 2 or y0 < 2 or x1 > width - 2 or y1 > height - 2:
            return True
        for bx0, by0, bx1, by1 in placed_boxes:
            if not (x1 < bx0 or x0 > bx1 or y1 < by0 or y0 > by1):
                return True
        return False

    if label_candidates:
        star_font = _load_preview_font(12)
        stroke_w = 2
        label_candidates.sort(key=lambda item: (0 if item[1] else 1, item[0]))

        for mag, is_highlight, px, py, radius, name in label_candidates:
            tb = draw.textbbox((0, 0), name, font=star_font, stroke_width=stroke_w)
            tw = tb[2] - tb[0]
            th = tb[3] - tb[1]
            pad = 3

            offsets = [
                (radius + pad, -th - 1),
                (radius + pad, 1),
                (-radius - pad - tw, -th - 1),
                (-radius - pad - tw, 1),
            ]
            chosen = None
            for dx, dy in offsets:
                tx, ty = px + dx, py + dy
                box = (tx - 2, ty - 2, tx + tw + 2, ty + th + 2)
                if not overlaps(box):
                    chosen = (tx, ty, box)
                    break

            if chosen is None and is_highlight:
                tx = float(np.clip(px + radius + pad, 4, max(4, width - tw - 4)))
                ty = float(np.clip(py - th - 1, 4, max(4, height - th - 4)))
                chosen = (tx, ty, (tx - 2, ty - 2, tx + tw + 2, ty + th + 2))

            if chosen is not None:
                tx, ty, box = chosen
                placed_boxes.append(box)
                text_color = (180, 20, 20) if is_highlight else (15, 35, 110)
                draw.text(
                    (tx, ty),
                    name,
                    fill=text_color,
                    font=star_font,
                    stroke_width=stroke_w,
                    stroke_fill=(255, 255, 255),
                )

    # ── 星座名ラベル描画 ───────────────────────────────────
    if show_constellation_names and const_lines:
        const_font = _load_preview_font(11)
        const_stroke = 2
        const_centers = compute_constellation_centers(const_lines, allowed_consts)
        # セグメント数が多い主要星座を優先して配置
        const_centers.sort(key=lambda c: -c["segment_count"])

        for cinfo in const_centers:
            px, py = project_ra_vec(cinfo["vec"])
            name = cinfo["name"]
            tb = draw.textbbox((0, 0), name, font=const_font, stroke_width=const_stroke)
            tw = tb[2] - tb[0]
            th = tb[3] - tb[1]

            # 中心・上下左右・斜め・少し広めのリングまで探索し、密集星座(オリオン座等)も確実に配置
            offsets = [
                (-tw / 2, -th / 2),
                (-tw / 2, -th - 8),
                (-tw / 2, 8),
                (10, -th / 2),
                (-tw - 10, -th / 2),
                (10, -th - 8),
                (-tw - 10, -th - 8),
                (10, 8),
                (-tw - 10, 8),
                (-tw / 2, -th - 22),
                (-tw / 2, 22),
                (26, -th / 2),
                (-tw - 26, -th / 2),
                (22, -th - 18),
                (-tw - 22, -th - 18),
                (22, 18),
                (-tw - 22, 18),
            ]
            chosen = None
            for dx, dy in offsets:
                tx, ty = px + dx, py + dy
                box = (tx - 2, ty - 2, tx + tw + 2, ty + th + 2)
                if not overlaps(box):
                    chosen = (tx, ty, box)
                    break

            if chosen is not None:
                tx, ty, box = chosen
                placed_boxes.append(box)
                draw.text(
                    (tx, ty),
                    name,
                    fill=(35, 115, 145),
                    font=const_font,
                    stroke_width=const_stroke,
                    stroke_fill=(255, 255, 255),
                )

    return im
