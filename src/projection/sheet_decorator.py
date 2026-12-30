"""
展開図出力シート装飾モジュール (HISTORICA Cartographic / Star Atlas Frame)

単なる展開図画像に対して、クラシックな地図帳・天文星図シート風の
二重枠線・タイトルヘッダー・グラフィック縮尺バー・凡例・投影メタデータを
付加します。地球儀モード・プラネタリウムモードの両方に対応します。
"""
import math
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.utils.pdf_exporter import (
    A4_PRINTABLE_HEIGHT_MM,
    A4_PRINTABLE_WIDTH_MM,
    compute_a4_landscape_scale_mm_per_px,
)

EARTH_RADIUS_KM = 6371.0

SHAPE_LABELS = {
    "truncated_icosahedron": ("切頂二十面体", "Truncated Icosahedron", 32),
    "gores": ("舟型円錐投影", "Globe Gores", 12),
    "tetrahedron": ("正四面体", "Tetrahedron", 4),
    "cube": ("正六面体", "Cube", 6),
    "parallelepiped": ("直方体", "Parallelepiped", 6),
    "octahedron": ("正八面体", "Octahedron", 8),
    "dodecahedron": ("正十二面体", "Dodecahedron", 12),
    "icosahedron": ("正二十面体 (ダイマクション)", "Icosahedron (Dymaxion)", 20),
}

METHOD_LABELS = {
    "canonical": "基本形 (ペパクラ標準)",
    "bfs": "幅優先探索 (BFS)",
    "random_walk": "ランダムウォーク",
}


def _load_font(size: int, bold: bool = False):
    candidates = (
        [
            "C:\\Windows\\Fonts\\meiryob.ttc",
            "C:\\Windows\\Fonts\\BIZ-UDGothicB.ttc",
            "C:\\Windows\\Fonts\\YuGothB.ttc",
            "C:\\Windows\\Fonts\\meiryo.ttc",
            "C:\\Windows\\Fonts\\msgothic.ttc",
        ]
        if bold
        else [
            "C:\\Windows\\Fonts\\meiryo.ttc",
            "C:\\Windows\\Fonts\\BIZ-UDGothicR.ttc",
            "C:\\Windows\\Fonts\\YuGothR.ttc",
            "C:\\Windows\\Fonts\\msgothic.ttc",
        ]
    )
    for fp in candidates:
        try:
            return ImageFont.truetype(fp, max(8, int(round(size))))
        except Exception:
            continue
    return ImageFont.load_default()


def _format_ra(ra_deg: float) -> str:
    ra_norm = ra_deg % 360.0
    total_min = int(round(ra_norm / 15.0 * 60.0))
    hours = (total_min // 60) % 24
    minutes = total_min % 60
    return f"{hours:02d}h{minutes:02d}m"


def _format_lat_lon(lat: float, lon: float) -> str:
    ns = "N" if lat >= 0 else "S"
    ew = "E" if lon >= 0 else "W"
    return f"{abs(lat):.0f}°{ns} / {abs(lon):.0f}°{ew}"


def _pick_nice_step(max_val: float, candidates: list[float]) -> float:
    chosen = candidates[0]
    for c in candidates:
        if c <= max_val:
            chosen = c
    return chosen


def _draw_compass_rose(draw: ImageDraw.Draw, cx: float, cy: float, r: float, font, fg_color, accent_color):
    """右下に添えるクラシカルな北方位マーク。"""
    # 外円
    draw.ellipse([cx - r, cy - r, cx + r, cy + r], outline=(160, 170, 185), width=max(1, int(r * 0.06)))
    # 北矢印（塗りつぶし右半分＋白左半分）
    tip = (cx, cy - r * 0.82)
    bot = (cx, cy + r * 0.82)
    left = (cx - r * 0.28, cy)
    right = (cx + r * 0.28, cy)
    draw.polygon([tip, right, (cx, cy)], fill=accent_color)
    draw.polygon([tip, left, (cx, cy)], fill=fg_color)
    draw.polygon([bot, left, (cx, cy)], outline=fg_color, fill=(245, 247, 250))
    draw.polygon([bot, right, (cx, cy)], outline=fg_color, fill=(215, 222, 232))
    # 東西の細針
    draw.line([(cx - r * 0.65, cy), (cx + r * 0.65, cy)], fill=(140, 150, 165), width=max(1, int(r * 0.05)))
    # "N" ラベル
    tb = draw.textbbox((0, 0), "N", font=font)
    tw, th = tb[2] - tb[0], tb[3] - tb[1]
    draw.text((cx - tw / 2, cy - r - th - r * 0.15), "N", fill=accent_color, font=font)


def decorate_unfolded_sheet(core_im: Image.Image, meta: dict) -> Image.Image:
    """
    展開図画像 `core_im` にタイトルヘッダー・二重枠線・縮尺スケールバー・凡例を付加して返す。
    元の展開図のピクセル比率は一切変形せず、周囲にシート領域を拡張して配置する。
    """
    if core_im.mode != "RGB":
        core_im = core_im.convert("RGB")

    cw, ch = core_im.size
    # シート幅は最低 1100px 相当を基準にバランス確保
    base_content_w = max(cw, int(ch * 1.15), 1100)
    u = base_content_w / 2000.0  # 2000px基準のスケール係数

    bg_color = (255, 255, 255)
    ink_dark = (26, 34, 48)
    ink_mid = (85, 96, 114)
    ink_light = (175, 184, 198)
    accent_color = (30, 88, 138)
    accent_red = (205, 65, 65)

    # PDF側で5mmの印刷余白を持つため、枠外余白は最小限に抑え、
    # シート全体のアスペクト比をA4横有効領域 (287:200) 以上に揃えて左右の無駄な余白を解消する
    outer_pad = max(6, int(round(10 * u)))
    inner_pad = max(12, int(round(18 * u)))
    header_h = max(76, int(round(116 * u)))
    footer_h = max(100, int(round(138 * u)))
    map_pad_y = max(8, int(round(10 * u)))

    total_h = (
        (outer_pad + inner_pad) * 2
        + header_h
        + map_pad_y * 2
        + ch
        + footer_h
    )
    a4_printable_aspect = A4_PRINTABLE_WIDTH_MM / A4_PRINTABLE_HEIGHT_MM
    natural_total_w = base_content_w + (outer_pad + inner_pad) * 2
    total_w = max(natural_total_w, int(round(total_h * a4_printable_aspect)))

    sheet = Image.new("RGB", (total_w, total_h), bg_color)
    draw = ImageDraw.Draw(sheet)

    # ── 展開図本体を中央にペースト ──
    frame_x0 = outer_pad
    frame_y0 = outer_pad
    frame_x1 = total_w - outer_pad
    frame_y1 = total_h - outer_pad

    inner_x0 = frame_x0 + inner_pad
    inner_x1 = frame_x1 - inner_pad
    header_y0 = frame_y0 + inner_pad
    header_y1 = header_y0 + header_h

    map_y0 = header_y1 + map_pad_y
    map_x0 = (total_w - cw) // 2
    sheet.paste(core_im, (map_x0, map_y0))

    footer_y0 = map_y0 + ch + map_pad_y
    footer_y1 = footer_y0 + footer_h

    # ── 二重外枠 ＆ 四隅の装飾 ──
    border_outer_w = max(2, int(round(3.0 * u)))
    border_inner_w = max(1, int(round(1.2 * u)))
    gap = max(5, int(round(8 * u)))

    draw.rectangle([frame_x0, frame_y0, frame_x1, frame_y1], outline=ink_dark, width=border_outer_w)
    draw.rectangle(
        [frame_x0 + gap, frame_y0 + gap, frame_x1 - gap, frame_y1 - gap],
        outline=ink_light,
        width=border_inner_w,
    )

    # 四隅の小さなアクセント矩形
    corner = max(6, int(round(10 * u)))
    for cx0, cy0 in [
        (frame_x0, frame_y0),
        (frame_x1 - corner, frame_y0),
        (frame_x0, frame_y1 - corner),
        (frame_x1 - corner, frame_y1 - corner),
    ]:
        draw.rectangle([cx0, cy0, cx0 + corner, cy0 + corner], fill=ink_dark)

    # ヘッダー・フッター区切り線
    sep_w = max(1, int(round(1.5 * u)))
    draw.line([(inner_x0, header_y1), (inner_x1, header_y1)], fill=ink_light, width=sep_w)
    draw.line([(inner_x0, footer_y0), (inner_x1, footer_y0)], fill=ink_light, width=sep_w)

    # ── フォント群 ──
    f_brand = _load_font(14 * u, bold=True)
    f_title = _load_font(32 * u, bold=True)
    f_sub = _load_font(16 * u, bold=False)
    f_sec = _load_font(14 * u, bold=True)
    f_body = _load_font(14 * u, bold=False)
    f_small = _load_font(13 * u, bold=False)

    # ── メタデータ展開 ──
    mode = meta.get("mode", "globe")
    shape = meta.get("shape", "truncated_icosahedron")
    method = meta.get("method", "canonical")
    shape_ja, shape_en, default_faces = SHAPE_LABELS.get(shape, (shape, shape, 0))
    face_count = meta.get("face_count") or default_faces
    if shape == "gores":
        shape_ja = f"舟型円錐投影 ({face_count}葉)"
        shape_en = f"Globe Gores ({face_count} segments)"
    method_ja = f"舟型展開 ({face_count}葉)" if shape == "gores" else METHOD_LABELS.get(method, method)
    offset_lat = float(meta.get("offset_lat", 0.0))
    offset_lon = float(meta.get("offset_lon", 0.0))
    flip_v = bool(meta.get("flip_vertical", False))
    add_grid = bool(meta.get("add_grid", False))
    lat_int = int(meta.get("lat_interval", 10))
    lon_int = int(meta.get("lon_interval", 15))
    draw_tabs = bool(meta.get("draw_tabs", True))
    draw_border = bool(meta.get("draw_border", True))
    preset_label = meta.get("preset_label") or ""
    custom_title = (meta.get("title") or "").strip()

    if custom_title:
        main_title = custom_title
    elif mode == "stars":
        main_title = f"星図展開図：{preset_label.split(' (')[0]}" if preset_label else "全天星図展開図"
    else:
        main_title = "世界地図展開図"

    sub_title = f"{shape_ja} ({shape_en})  /  {face_count}面  /  {method_ja}"

    # ── 1. 上部ヘッダー帯 ──
    brand_text = (
        "HISTORICA  |  CELESTIAL PLANETARIUM SHEET"
        if mode == "stars"
        else "HISTORICA  |  CARTOGRAPHIC GLOBE SHEET"
    )
    draw.text((inner_x0, header_y0 + 2 * u), brand_text, fill=accent_color, font=f_brand)
    draw.text((inner_x0, header_y0 + 22 * u), main_title, fill=ink_dark, font=f_title)
    draw.text((inner_x0, header_y0 + 74 * u), sub_title, fill=ink_mid, font=f_sub)

    # 右上：投影スペック一覧（右揃え）
    spec_lines = []
    if mode == "stars":
        ra_target = (180.0 - offset_lon) % 360.0
        spec_lines.append(f"投影中心: 赤経 {_format_ra(ra_target)} / 赤緯 {offset_lat:+.0f}°")
        mag_limit = float(meta.get("mag_limit", 2.5))
        spec_lines.append(f"収録等級: 〜{mag_limit:.1f}等星  (Hipparcos星表)")
        opts = []
        if meta.get("show_names"):
            opts.append("恒星名")
        if meta.get("show_constellation_names"):
            opts.append("星座名")
        if add_grid:
            opts.append(f"赤道座標 {lat_int}°/{lon_int}°")
        if flip_v:
            opts.append("天地反転")
        spec_lines.append("表示: " + ("・".join(opts) if opts else "星・星座線のみ"))
        spec_lines.append("仕様: 外表面印刷・山折り組立 (ピンホール投影対応)")
    else:
        spec_lines.append(f"投影中心: {_format_lat_lon(offset_lat, offset_lon)}")
        grid_txt = f"あり (緯度{lat_int}° / 経度{lon_int}°)" if add_grid else "なし"
        spec_lines.append(f"緯経線グリッド: {grid_txt}")
        spec_lines.append(f"投影方式: 球面多面体展開  /  天地反転: {'ON' if flip_v else 'OFF'}")
        spec_lines.append("仕様: ペーパークラフト地球儀展開図")

    line_step = 24 * u
    sy = header_y0 + 6 * u
    for line in spec_lines:
        tb = draw.textbbox((0, 0), line, font=f_body)
        lw_px = tb[2] - tb[0]
        draw.text((inner_x1 - lw_px, sy), line, fill=ink_mid, font=f_body)
        sy += line_step

    # ── 2. 下部フッター帯 ──
    foot_content_y = footer_y0 + 10 * u
    avail_w = inner_x1 - inner_x0

    # 左ブロック (36%): 縮尺・スケールバー
    scale_x0 = inner_x0
    scale_area_w = avail_w * 0.35

    px_per_unit = float(meta.get("px_per_unit") or 0.0)
    # A4横印刷(有効領域 287mm x 200mm)時の実測スケールに完全一致する完成球直径目安
    mm_per_px = compute_a4_landscape_scale_mm_per_px(total_w, total_h)
    r_mm = px_per_unit * mm_per_px if px_per_unit > 0 else 0.0
    diam_cm = (2.0 * r_mm) / 10.0

    if mode == "globe":
        draw.text((scale_x0, foot_content_y), "縮尺 / GRAPHIC SCALE (赤道基準)", fill=ink_dark, font=f_sec)
        bar_y = foot_content_y + 28 * u
        bar_h = max(8, int(round(11 * u)))
        max_bar_px = scale_area_w * 0.85

        if px_per_unit > 0:
            px_per_km = px_per_unit / EARTH_RADIUS_KM
            max_km = max_bar_px / max(px_per_km, 1e-9)
            bar_km = _pick_nice_step(max_km, [1000, 2000, 3000, 4000, 5000, 8000, 10000, 15000, 20000])
            bar_px = min(max_bar_px, bar_km * px_per_km)
        else:
            bar_km = 5000
            bar_px = max_bar_px * 0.7

        # 4分割チェッカーバー
        segs = 4
        seg_w = bar_px / segs
        for idx in range(segs):
            sx0 = scale_x0 + idx * seg_w
            sx1 = sx0 + seg_w
            fill_c = ink_dark if idx % 2 == 0 else bg_color
            draw.rectangle([sx0, bar_y, sx1, bar_y + bar_h], fill=fill_c, outline=ink_dark, width=max(1, int(u)))

        # 目盛りラベル (0, 中間, 最大)
        for frac, lbl in [(0.0, "0"), (0.5, f"{int(bar_km // 2):,}"), (1.0, f"{int(bar_km):,} km")]:
            lx = scale_x0 + bar_px * frac
            draw.text((lx, bar_y + bar_h + 5 * u), lbl, fill=ink_mid, font=f_small)

        if r_mm > 0:
            scale_denom = int(round((EARTH_RADIUS_KM * 1_000_000.0) / r_mm))
            # 見やすく百万単位に丸める
            scale_denom_m = max(1, int(round(scale_denom / 1_000_000.0)))
            info_txt = f"A4横印刷目安: 縮尺 約 1 : {scale_denom_m:,},000,000  (完成球径 約 {diam_cm:.1f} cm)"
        else:
            info_txt = "※多面体展開による球面近似スケール"
        draw.text((scale_x0, bar_y + bar_h + 29 * u), info_txt, fill=ink_mid, font=f_small)

    else:
        draw.text((scale_x0, foot_content_y), "天球角距離 / ANGULAR SCALE", fill=ink_dark, font=f_sec)
        bar_y = foot_content_y + 28 * u
        bar_h = max(8, int(round(11 * u)))
        max_bar_px = scale_area_w * 0.85

        if px_per_unit > 0:
            px_per_deg = px_per_unit * (math.pi / 180.0)
            max_deg = max_bar_px / max(px_per_deg, 1e-9)
            bar_deg = _pick_nice_step(max_deg, [10, 20, 30, 40, 60, 90, 120])
            bar_px = min(max_bar_px, bar_deg * px_per_deg)
        else:
            bar_deg = 30
            bar_px = max_bar_px * 0.7

        segs = 4
        seg_w = bar_px / segs
        for idx in range(segs):
            sx0 = scale_x0 + idx * seg_w
            sx1 = sx0 + seg_w
            fill_c = accent_color if idx % 2 == 0 else bg_color
            draw.rectangle([sx0, bar_y, sx1, bar_y + bar_h], fill=fill_c, outline=ink_dark, width=max(1, int(u)))

        for frac, lbl in [(0.0, "0°"), (0.5, f"{int(bar_deg // 2)}°"), (1.0, f"{int(bar_deg)}°")]:
            lx = scale_x0 + bar_px * frac
            draw.text((lx, bar_y + bar_h + 5 * u), lbl, fill=ink_mid, font=f_small)

        if diam_cm > 0:
            info_txt = f"A4横印刷目安: 完成天球径 約 {diam_cm:.1f} cm  (外接球半径 R 基準)"
        else:
            info_txt = "※天球大円角距離の展開図基準スケール"
        draw.text((scale_x0, bar_y + bar_h + 29 * u), info_txt, fill=ink_mid, font=f_small)

    # 縦区切り線
    div_x = inner_x0 + avail_w * 0.37
    draw.line([(div_x, foot_content_y), (div_x, footer_y1 - 8 * u)], fill=ink_light, width=max(1, int(u)))

    # ── 右ブロック: 凡例 (LEGEND) ──
    leg_x0 = div_x + 24 * u
    draw.text((leg_x0, foot_content_y), "凡例 / LEGEND", fill=ink_dark, font=f_sec)

    # 上段: ペパクラ・グリッド凡例を横並び
    row1_y = foot_content_y + 28 * u
    cur_x = leg_x0
    sym_w = 34 * u
    item_gap = 28 * u

    def draw_line_legend(x, y, color, lw, text):
        mid_y = y + 9 * u
        draw.line([(x, mid_y), (x + sym_w, mid_y)], fill=color, width=max(1, int(round(lw))))
        draw.text((x + sym_w + 8 * u, y), text, fill=ink_mid, font=f_small)
        tb = draw.textbbox((0, 0), text, font=f_small)
        return x + sym_w + 8 * u + (tb[2] - tb[0]) + item_gap

    if draw_border:
        cur_x = draw_line_legend(cur_x, row1_y, (0, 0, 0), 2.5 * u, "切り取り線")
        if mode == "stars":
            cur_x = draw_line_legend(cur_x, row1_y, (170, 170, 170), 1.5 * u, "折り線")

    if draw_tabs:
        # のりしろ台形アイコン
        ty0, ty1 = row1_y + 3 * u, row1_y + 15 * u
        draw.polygon(
            [
                (cur_x, ty1),
                (cur_x + 6 * u, ty0),
                (cur_x + sym_w - 6 * u, ty0),
                (cur_x + sym_w, ty1),
            ],
            fill=(210, 210, 210),
            outline=(40, 40, 40),
        )
        draw.text((cur_x + sym_w + 8 * u, row1_y), "のりしろ", fill=ink_mid, font=f_small)
        tb = draw.textbbox((0, 0), "のりしろ", font=f_small)
        cur_x += sym_w + 8 * u + (tb[2] - tb[0]) + item_gap

    if add_grid:
        eq_lbl = "天の赤道" if mode == "stars" else "赤道"
        mer_lbl = "0h/12h赤経" if mode == "stars" else "本初子午線"
        cur_x = draw_line_legend(cur_x, row1_y, (220, 95, 95), 2.2 * u, eq_lbl)
        cur_x = draw_line_legend(cur_x, row1_y, (95, 115, 220), 2.2 * u, mer_lbl)
        cur_x = draw_line_legend(cur_x, row1_y, (190, 190, 190), 1.2 * u, "緯経線")

    # 下段: モード固有凡例
    row2_y = row1_y + 32 * u
    if mode == "stars":
        # 恒星等級サンプル（実寸）
        cur_x = leg_x0
        draw.text((cur_x, row2_y + 2 * u), "等級:", fill=ink_dark, font=f_small)
        tb = draw.textbbox((0, 0), "等級:", font=f_small)
        cur_x += (tb[2] - tb[0]) + 14 * u

        from src.projection.vector_star_projector import compute_star_radius_px

        res_factor = float(meta.get("star_res_factor") or (cw / 2000.0))
        mag_limit = float(meta.get("mag_limit", 2.5))
        sample_mags = [0, 1, 2, 3, 4]
        sample_mags = [m for m in sample_mags if m <= max(2, int(math.ceil(mag_limit)))]
        mid_y = row2_y + 11 * u
        for m in sample_mags:
            rad = compute_star_radius_px(m, res_factor)
            # 凡例内に綺麗に収まるよう上限をクリップ
            rad = min(rad, 11.0 * u)
            draw.ellipse([cur_x - rad, mid_y - rad, cur_x + rad, mid_y + rad], fill=(0, 0, 0))
            lbl = f"{m}等"
            draw.text((cur_x + rad + 5 * u, row2_y + 2 * u), lbl, fill=ink_mid, font=f_small)
            tb = draw.textbbox((0, 0), lbl, font=f_small)
            cur_x += rad + 5 * u + (tb[2] - tb[0]) + 20 * u

        # 星座線
        cur_x = draw_line_legend(cur_x, row2_y + 2 * u, (110, 175, 235), 2.0 * u, "星座線")

        # 注目星（ハイライト）
        if meta.get("has_highlights"):
            r_in = 3.5 * u
            r_out = 7.5 * u
            draw.ellipse([cur_x + r_out - r_in, mid_y - r_in, cur_x + r_out + r_in, mid_y + r_in], fill=(0, 0, 0))
            draw.ellipse(
                [cur_x, mid_y - r_out, cur_x + r_out * 2, mid_y + r_out],
                outline=accent_red,
                width=max(1, int(round(1.8 * u))),
            )
            lbl = "注目星"
            draw.text((cur_x + r_out * 2 + 7 * u, row2_y + 2 * u), lbl, fill=accent_red, font=f_small)
            tb = draw.textbbox((0, 0), lbl, font=f_small)
            cur_x += r_out * 2 + 7 * u + (tb[2] - tb[0]) + 20 * u

        if meta.get("show_constellation_names"):
            draw.text((cur_x, row2_y + 2 * u), "星座名", fill=(35, 115, 145), font=f_small)

    else:
        # 地球儀モード：補足＆右端に北方位マーク
        note = "組立ガイド: 実線で切り抜き、折り目に沿って山折りにしてのりしろを接着します。"
        draw.text((leg_x0, row2_y + 6 * u), note, fill=ink_mid, font=f_small)

        rose_r = min(38 * u, (footer_h - 46 * u) * 0.48)
        if rose_r >= 16:
            _draw_compass_rose(
                draw,
                inner_x1 - rose_r - 12 * u,
                footer_y0 + footer_h * 0.56,
                rose_r,
                f_sec,
                ink_dark,
                accent_color,
            )

    # コピーライト／生成フッター（外枠の下中央に控えめに）
    return sheet
