"""
プラネタリウム（天球星図）専用の直接ベクタ投影エンジン

正距円筒図法のラスタ画像を経由せず、3D天球座標 (RA, Dec) から
多面体／舟型展開図の2Dキャンバスへ直接フォワード投影して描画します。

特徴:
- 高緯度（極付近）でも星は完全な正円・歪みゼロ
- 恒星名テキストは展開図2D平面に直接描画するため左右反転（鏡文字）ゼロ＆高精細
- ピンホール・プラネタリウム仕様:
  全形状の印刷面を球体の外表面（山折り組み立て面）に自動統一し、
  中心から光を投影（または内側から見上げた）ときに実際の夜空と同じ星座配置になるよう投影
"""
import numpy as np
import matplotlib.path as mpath
from PIL import Image, ImageDraw, ImageFont

from src.projection.sheet_decorator import decorate_unfolded_sheet
from src.utils.pdf_exporter import (
    A4_PRINTABLE_WIDTH_MM,
    compute_a4_landscape_scale_mm_per_px,
    save_image_high_quality,
)
from src.utils.constellation_names import (
    compute_constellation_centers,
    normalize_constellation_set,
)
from src.utils.star_names import STAR_NAME_MAP, get_star_name


def _ra_dec_to_unit_vec(ra_deg: float, dec_deg: float) -> np.ndarray:
    """赤経(RA)・赤緯(Dec) [度] から実際の3D天球単位ベクトル(右手系)を返す"""
    ra = np.radians(ra_deg)
    dec = np.radians(dec_deg)
    return np.array([
        np.cos(dec) * np.cos(ra),
        np.cos(dec) * np.sin(ra),
        np.sin(dec),
    ], dtype=float)


def _normalize(v: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    if n < 1e-10:
        return fallback.copy()
    return v / n


def _build_orthonormal_basis(primary: np.ndarray, up_hint: np.ndarray) -> np.ndarray:
    """
    primary を第1軸、up_hint の primary 直交成分を第2軸、
    外積を第3軸とする右手系正規直交基底 (3x3, 列ベクトル) を構築する。
    """
    e1 = _normalize(primary, np.array([1.0, 0.0, 0.0]))
    # up_hint が primary と平行な場合のフォールバック
    proj = up_hint - np.dot(up_hint, e1) * e1
    if np.linalg.norm(proj) < 1e-6:
        alt = np.array([0.0, 1.0, 0.0]) if abs(e1[0]) > 0.9 else np.array([1.0, 0.0, 0.0])
        proj = alt - np.dot(alt, e1) * e1
    e2 = _normalize(proj, np.array([0.0, 0.0, 1.0]))
    e3 = np.cross(e1, e2)
    return np.column_stack([e1, e2, e3])


def compute_star_radius_px(mag: float, res_factor: float) -> float:
    """等級 mag と A4 印刷スケール係数 res_factor（A4長辺287mm ≒ 2000*res_factor px）から
    ピンホール穿孔に適した星ドット半径 (px) を返す。

    A4印刷時の穿孔直径目安:
      -1.5等(シリウス): 約 1.9mm / 0等: 約 1.5mm / 1等: 約 1.3mm
       2等: 約 1.0mm / 3等: 約 0.8mm / 4等: 約 0.5mm / 5等〜: 約 0.35mm
    """
    coeff = max(1.2, 4.9 - 0.86 * (float(mag) - 0.5))
    return max(1.0, coeff * float(res_factor))


def _load_japanese_font(size: int):
    font_paths = [
        "C:\\Windows\\Fonts\\meiryo.ttc",
        "C:\\Windows\\Fonts\\BIZ-UDGothicR.ttc",
        "C:\\Windows\\Fonts\\msgothic.ttc",
    ]
    for fp in font_paths:
        try:
            return ImageFont.truetype(fp, size)
        except Exception:
            continue
    return ImageFont.load_default()


class VectorStarProjector:
    """
    3D天球データ（恒星・星座線・天球グリッド）を展開図2D平面へ直接ベクタ投影するクラス。
    """

    def __init__(self, transformations: dict, development_data: dict, shape: str = "truncated_icosahedron"):
        self.transformations = transformations
        self.development_data = development_data
        self.shape = shape
        self.is_gores = (shape == "gores") or any(
            info.get("type") == "gore-segment" for info in development_data.values()
        )

        # 展開図2Dバウンディングボックス
        xs, ys = [], []
        for info in development_data.values():
            for c in info["coordinates"]:
                xs.append(c[1])
                ys.append(c[2])
        self.x_min, self.x_max = (min(xs), max(xs)) if xs else (-1.0, 1.0)
        self.y_min, self.y_max = (min(ys), max(ys)) if ys else (-1.0, 1.0)

        # 多面体モード用：各面の外向き法線・距離・変換行列・2Dパスを事前構築
        self.mirror_x = False
        self.last_px_scale = None
        self.last_res_factor = None
        self.faces_info = {}
        if not self.is_gores:
            self._prepare_polyhedron_faces()
        else:
            self._prepare_gore_segments()

    def _prepare_polyhedron_faces(self):
        nz_list = []
        raw_faces = {}
        for fid, trans in self.transformations.items():
            if fid not in self.development_data:
                continue
            R = np.array(trans["rotation_matrix"], dtype=float)
            t = np.array(trans["translation_vector"], dtype=float)
            pe = trans["plane_equation"]
            n = np.array([pe["a"], pe["b"], pe["c"]], dtype=float)
            n = _normalize(n, np.array([0.0, 0.0, 1.0]))

            # 展開図2D中心を3Dに戻して、法線が必ず原点から外向きになるよう正規化
            c2d = np.array([
                self.development_data[fid]["center"][0],
                self.development_data[fid]["center"][1],
                0.0,
            ], dtype=float)
            center3d = (c2d - t) @ R
            if np.dot(n, center3d) < 0:
                n = -n
            d_out = float(np.dot(n, center3d))
            if d_out <= 1e-9:
                d_out = float(np.linalg.norm(center3d))

            n2d = R @ n
            nz_list.append(float(n2d[2]))

            coords = self.development_data[fid]["coordinates"]
            poly_verts = np.array([[c[1], c[2]] for c in coords], dtype=float)
            raw_faces[fid] = {
                "R": R,
                "R_T": R.T,
                "t": t,
                "n_out": n,
                "d_out": d_out,
                "poly_verts": poly_verts,
                "path": mpath.Path(poly_verts),
            }

        # (R @ outward_normal).z < 0 の展開図（例: truncated_icosahedron）は
        # 2D面が球体の「内側」向きになっているため、描画時にX軸反転して
        # 「外表面（山折りで組み立てる印刷面）」へ統一する。
        if nz_list and float(np.mean(nz_list)) < 0.0:
            self.mirror_x = True

        self.faces_info = raw_faces

    def _prepare_gore_segments(self):
        # 舟型セグメントを経度範囲で整理
        self.gore_segments = []
        num_gores = len(self.development_data)
        gore_width = 360.0 / max(num_gores, 1)
        for fid, info in self.development_data.items():
            center_lon = float(info.get("gore_center_lon", -180.0 + (fid + 0.5) * gore_width))
            layout_center_x = float(info.get("layout_center_lon", center_lon))
            scale_fact = float(info.get("scale_fact", 2.0 / 180.0))
            half_width = float(info.get("half_lon_span", gore_width / 2.0))
            ys = [float(c[2]) for c in info["coordinates"]]
            self.gore_segments.append({
                "face_id": fid,
                "center_lon": center_lon,
                "half_width": half_width,
                "layout_center_x": layout_center_x,
                "scale_fact": scale_fact,
                "lat_min": min(ys) / scale_fact if ys else -90.0,
                "lat_max": max(ys) / scale_fact if ys else 90.0,
            })

    def _compute_alignment_matrix(self, offset_lat: float, offset_lon: float) -> np.ndarray:
        """
        プレビュー画面の赤十字 (offset_lat, offset_lon) が指す天球座標
          ra_target = (180 - offset_lon) % 360, dec_target = offset_lat
        を展開図のバウンディングボックス中央へ配置し、かつ「北が上」になる
        純粋な3D回転行列 M_align (det = +1) を算出する。
        """
        ra_target = (180.0 - offset_lon) % 360.0
        dec_target = offset_lat
        v_target = _ra_dec_to_unit_vec(ra_target, dec_target)

        # 天球側の上方向（天の北極方向）
        north_pole = np.array([0.0, 0.0, 1.0], dtype=float)
        if abs(dec_target) > 89.5:
            # 極付近の特異点回避：赤経 ra_target 方向の接ベクトルを基準にする
            ra_rad = np.radians(ra_target)
            sign = -1.0 if dec_target > 0 else 1.0
            north_hint = np.array([sign * np.cos(ra_rad), sign * np.sin(ra_rad), 0.0], dtype=float)
        else:
            north_hint = north_pole
        B_sky = _build_orthonormal_basis(v_target, north_hint)

        if self.is_gores:
            # 舟型では赤道中央 (lon=0, lat=0) を中心、+Z を上方向とする
            B_poly = _build_orthonormal_basis(
                np.array([1.0, 0.0, 0.0]),
                np.array([0.0, 0.0, 1.0]),
            )
            return B_poly @ B_sky.T

        # 多面体：展開図2D中心に最も近い面を基準にする
        cx = (self.x_min + self.x_max) / 2.0
        cy = (self.y_min + self.y_max) / 2.0
        best_fid = None
        best_dist = float("inf")
        for fid, info in self.development_data.items():
            if fid not in self.faces_info:
                continue
            fc = info["center"]
            d = (fc[0] - cx) ** 2 + (fc[1] - cy) ** 2
            if d < best_dist:
                best_dist = d
                best_fid = fid

        if best_fid is None:
            return np.eye(3)

        finfo = self.faces_info[best_fid]
        R = finfo["R"]
        t = finfo["t"]
        # 展開図中心に最も近い面の2D中心から3D単位ベクトルを算出
        fc = self.development_data[best_fid]["center"]
        p3d_c = (np.array([fc[0], fc[1], 0.0]) - t) @ R
        u_center = _normalize(p3d_c, np.array([1.0, 0.0, 0.0]))

        # 展開図の「上方向 (+Y)」に対応する3D接ベクトルを算出
        eps = 1e-3
        p3d_up = (np.array([fc[0], fc[1] + eps, 0.0]) - t) @ R
        u_up_hint = p3d_up - p3d_c
        B_poly = _build_orthonormal_basis(u_center, u_up_hint)

        return B_poly @ B_sky.T

    def _project_unit_vec(self, v3d: np.ndarray):
        """
        回転済み3D単位ベクトルを展開図2D座標 (face_id, x2d, y2d) へ直接射影する。
        """
        if self.is_gores:
            lat = float(np.degrees(np.arcsin(np.clip(v3d[2], -1.0, 1.0))))
            lon = float(np.degrees(np.arctan2(v3d[1], v3d[0])))
            # ピンホール・プラネタリウム（外表面＝山折り印刷面）：
            # 3D球面をそのまま外から見ると東(+lon)が右になる
            best_seg = None
            best_abs_d = float("inf")
            for seg in self.gore_segments:
                # 緯度帯分割時は、緯度が帯の範囲内にある面だけを候補にする
                if lat < seg["lat_min"] - 1e-6 or lat > seg["lat_max"] + 1e-6:
                    continue
                d_lon = lon - seg["center_lon"]
                if d_lon > 180.0:
                    d_lon -= 360.0
                if d_lon < -180.0:
                    d_lon += 360.0
                if abs(d_lon) < best_abs_d:
                    best_abs_d = abs(d_lon)
                    best_seg = (seg, d_lon)
            if best_seg is None:
                return None
            seg, d_lon = best_seg
            vx = (seg["layout_center_x"] + d_lon * np.cos(np.radians(lat))) * seg["scale_fact"]
            vy = lat * seg["scale_fact"]
            return seg["face_id"], float(vx), float(vy)

        # 多面体：原点からの半直線 t * v3d と各面の交点 t > 0 を小さい順に調べる
        candidates = []
        for fid, finfo in self.faces_info.items():
            denom = float(np.dot(finfo["n_out"], v3d))
            if denom <= 1e-9:
                continue
            t_val = finfo["d_out"] / denom
            if t_val > 0.0:
                candidates.append((t_val, fid, finfo))

        if not candidates:
            return None

        candidates.sort(key=lambda item: item[0])
        for t_val, fid, finfo in candidates:
            p3d = t_val * v3d
            p2d = p3d @ finfo["R_T"] + finfo["t"]
            if finfo["path"].contains_point((p2d[0], p2d[1]), radius=1e-5):
                return fid, float(p2d[0]), float(p2d[1])

        # 辺上の微小誤差で漏れた場合、最小tの面を採用（フォールバック）
        t_val, fid, finfo = candidates[0]
        p3d = t_val * v3d
        p2d = p3d @ finfo["R_T"] + finfo["t"]
        if finfo["path"].contains_point((p2d[0], p2d[1]), radius=1e-2):
            return fid, float(p2d[0]), float(p2d[1])
        return None

    def _to_canvas_2d(self, x2d: float, y2d: float) -> tuple[float, float]:
        """mirror_x を適用した外表面統一2D座標を返す"""
        if self.mirror_x:
            return (self.x_min + self.x_max) - x2d, y2d
        return x2d, y2d

    def project(self, stars: list, const_lines: list, options: dict) -> np.ndarray:
        """
        天球データを展開図2Dキャンバスに直接ベクタ描画して保存する。
        """
        output_path = options["output_image_path"]
        offset_lat = float(options.get("offset_lat", 0.0))
        offset_lon = float(options.get("offset_lon", 0.0))
        mag_limit = float(options.get("mag_limit", 2.5))
        show_names = bool(options.get("show_names", False))
        show_constellation_names = bool(options.get("show_constellation_names", False))
        name_limit = float(options.get("name_limit", mag_limit))
        only_preset = bool(options.get("only_preset", False))
        highlight_stars = set(options.get("highlight_stars") or [])
        allowed_consts = options.get("filter_constellations")
        allowed_norm = normalize_constellation_set(allowed_consts)
        add_grid = bool(options.get("add_grid", False))
        lat_interval = max(1, int(options.get("lat_interval", 10)))
        lon_interval = max(1, int(options.get("lon_interval", 15)))
        flip_vertical = bool(options.get("flip_vertical", False))
        decorate_sheet = bool(options.get("decorate_sheet", True))
        progress_cb = options.get("progress_callback")

        def report(pct: int, msg: str):
            if callable(progress_cb):
                try:
                    progress_cb(pct, msg)
                except Exception:
                    pass

        report(25, "天球グリッド・星座線を描画中...")

        draw_border = bool(options.get("draw_border", True))
        border_width = int(options.get("border_width", 3))
        border_color = options.get("border_color", (0, 0, 0))
        draw_tabs = bool(options.get("draw_tabs", True))
        tab_width_ratio = float(options.get("tab_width_ratio", 0.15 if not self.is_gores else 0.05))
        suppress_tab_edges = options.get("suppress_tab_edges") or set()
        tab_color = (210, 210, 210)
        bg_color = options.get("bg_color", (255, 255, 255))[:3]
        # 白黒反転: 面を黒、星・文字を白系にする（シート余白とのりしろは白/灰のまま）
        invert_colors = bool(options.get("invert_colors", False))
        face_color = (0, 0, 0) if invert_colors else bg_color
        star_color = (255, 255, 255) if invert_colors else (0, 0, 0)
        if invert_colors:
            border_color = (150, 150, 150)

        subset_face_ids = options.get("subset_face_ids")
        if subset_face_ids is not None:
            render_dev = {
                fid: self.development_data[fid]
                for fid in subset_face_ids
                if fid in self.development_data
            }
        else:
            render_dev = self.development_data
        render_face_set = set(render_dev.keys())

        # 出力解像度の計算（quality と scale に基づいて決定。分割シート時は全体と統一）
        quality = options.get("quality", "medium")
        scale_param = float(options.get("scale", 300) or 300)
        base_width_map = {
            "preview": 1200,
            "low": 1800,
            "medium": 2600,
            "high": 4000,
        }
        base_w = base_width_map.get(quality, 2600)

        canvas_bbox = options.get("canvas_bbox")
        px_scale_override = options.get("px_scale_override")
        if canvas_bbox is not None:
            bx_min, bx_max, by_min, by_max = canvas_bbox
            plot_size_x = max(float(bx_max) - float(bx_min), 1e-6)
            plot_size_y = max(float(by_max) - float(by_min), 1e-6)
            plot_cx = (float(bx_min) + float(bx_max)) / 2.0
            plot_cy = (float(by_min) + float(by_max)) / 2.0
        else:
            zoom = 1.12
            plot_size_x = max((self.x_max - self.x_min) * zoom, 1e-6)
            plot_size_y = max((self.y_max - self.y_min) * zoom, 1e-6)
            plot_cx = (self.x_min + self.x_max) / 2.0
            plot_cy = (self.y_min + self.y_max) / 2.0

        if px_scale_override is not None and float(px_scale_override) > 0:
            px_scale = float(px_scale_override)
            dymax_xsize = max(50, int(round(plot_size_x * px_scale)))
            dymax_ysize = max(50, int(round(plot_size_y * px_scale)))
            # ピクセル丸め後に実測 px_scale を揃える
            px_scale = dymax_xsize / plot_size_x
        else:
            dymax_xsize = int(np.clip(base_w * (300.0 / max(scale_param, 100.0)), 800, 6000))
            aspect = plot_size_x / plot_size_y
            dymax_ysize = max(400, int(dymax_xsize / aspect))
            px_scale = dymax_xsize / plot_size_x

        # 解像度に応じた線幅・サイズスケール（A4印刷上の物理サイズ基準。分割シート時は明示値を使用）
        res_factor_override = options.get("res_factor_override")
        if res_factor_override is not None and float(res_factor_override) > 0:
            res_factor = float(res_factor_override)
        else:
            mm_per_px = compute_a4_landscape_scale_mm_per_px(dymax_xsize, dymax_ysize)
            a4_long_px = A4_PRINTABLE_WIDTH_MM / max(mm_per_px, 1e-6)
            res_factor = a4_long_px / 2000.0
        if subset_face_ids is None:
            self.last_px_scale = px_scale
            self.last_res_factor = res_factor

        def world2d_to_pixel(x2d: float, y2d: float) -> tuple[float, float]:
            cx2d, cy2d = self._to_canvas_2d(x2d, y2d)
            px = (cx2d - plot_cx) * px_scale + dymax_xsize / 2.0
            if flip_vertical:
                py = dymax_ysize / 2.0 + (cy2d - plot_cy) * px_scale
            else:
                py = dymax_ysize / 2.0 - (cy2d - plot_cy) * px_scale
            return px, py

        # 回転行列の構築（赤十字ターゲットを展開図中央・北を上へ）
        M_align = self._compute_alignment_matrix(offset_lat, offset_lon)

        im = Image.new("RGB", (dymax_xsize, dymax_ysize), bg_color)
        draw = ImageDraw.Draw(im)

        print(
            f"[VectorStarProjector] shape={self.shape}, size=({dymax_xsize}x{dymax_ysize}), "
            f"mirror_x={self.mirror_x}, flip_v={flip_vertical}",
            flush=True,
        )

        def canvas2d_to_pixel(v):
            px = (v[0] - plot_cx) * px_scale + dymax_xsize / 2.0
            if flip_vertical:
                py = dymax_ysize / 2.0 + (v[1] - plot_cy) * px_scale
            else:
                py = dymax_ysize / 2.0 - (v[1] - plot_cy) * px_scale
            return int(round(px)), int(round(py))

        # ── 0. 辺の集計と、のりしろ（背面レイヤー）＋投影面マスクの描画 ──
        edge_counts_2d = {}
        edge_groups_3d = {}
        if (draw_border or draw_tabs) and render_dev:
            def get_2d_key(v1, v2):
                p1 = (round(v1[0], 6), round(v1[1], 6))
                p2 = (round(v2[0], 6), round(v2[1], 6))
                return tuple(sorted((p1, p2)))

            for face_id, face_info in render_dev.items():
                coords = face_info["coordinates"]
                c_canvas = np.array(self._to_canvas_2d(face_info["center"][0], face_info["center"][1]))
                n = len(coords)
                for i in range(n):
                    v1_id, v1_x, v1_y = coords[i][0], coords[i][1], coords[i][2]
                    v2_id, v2_x, v2_y = coords[(i + 1) % n][0], coords[(i + 1) % n][1], coords[(i + 1) % n][2]
                    v1_c = self._to_canvas_2d(v1_x, v1_y)
                    v2_c = self._to_canvas_2d(v2_x, v2_y)
                    key_2d = get_2d_key(v1_c, v2_c)
                    edge_counts_2d[key_2d] = edge_counts_2d.get(key_2d, 0) + 1
                    key_3d = tuple(sorted((int(v1_id), int(v2_id))))
                    edge_groups_3d.setdefault(key_3d, []).append({
                        "face_id": face_id,
                        "face_info": face_info,
                        "v1_c": v1_c,
                        "v2_c": v2_c,
                        "center_c": c_canvas,
                        "key_2d": key_2d,
                    })

        border_ref_px = float(options.get("border_ref_px") or max(dymax_xsize, dymax_ysize))
        scaled_border_w = max(1, int(round(float(border_width) * (border_ref_px / 3000.0))))

        if draw_tabs and render_dev:
            drawn_tabs_3d = set()
            for key_3d, occurrences in edge_groups_3d.items():
                for occ in occurrences:
                    if (edge_counts_2d[occ["key_2d"]] == 1
                            and key_3d not in drawn_tabs_3d
                            and key_3d not in suppress_tab_edges):
                        v1 = np.array(occ["v1_c"], dtype=float)
                        v2 = np.array(occ["v2_c"], dtype=float)
                        finfo = occ["face_info"]
                        if finfo.get("type") == "gore-segment":
                            mid_x = (v1[0] + v2[0]) / 2.0
                            layout_center_x = finfo.get("layout_center_lon", 0) * finfo.get("scale_fact", 1.0)
                            if mid_x < layout_center_x:
                                continue

                        drawn_tabs_3d.add(key_3d)
                        vec = v2 - v1
                        vec_len = np.linalg.norm(vec)
                        if vec_len < 1e-8:
                            continue
                        vec_unit = vec / vec_len
                        mid = (v1 + v2) / 2.0
                        out_dir = mid - occ["center_c"]
                        normal = np.array([-vec_unit[1], vec_unit[0]])
                        if np.dot(normal, out_dir) < 0:
                            normal = -normal
                        tab_h = vec_len * tab_width_ratio
                        if finfo.get("type") == "gore-segment":
                            # 舟型はセグメント辺が短く辺長比例ではのりしろが
                            # 潰れてしまうため、舟型の幅を基準にする
                            gore_xs = [c[1] for c in finfo["coordinates"]]
                            tab_h = max(tab_h, (max(gore_xs) - min(gore_xs)) * 0.25)
                        tab_taper = min(tab_h * 0.5, vec_len * 0.45)
                        t1 = v1 + normal * tab_h + vec_unit * tab_taper
                        t2 = v2 + normal * tab_h - vec_unit * tab_taper
                        p1_pix = canvas2d_to_pixel(v1)
                        p2_pix = canvas2d_to_pixel(v2)
                        t1_pix = canvas2d_to_pixel(t1)
                        t2_pix = canvas2d_to_pixel(t2)
                        tab_outline = border_color if draw_border else None
                        tab_outline_w = max(1, scaled_border_w // 2)
                        draw.polygon(
                            [p1_pix, t1_pix, t2_pix, p2_pix],
                            fill=tab_color,
                            outline=tab_outline,
                            width=tab_outline_w,
                        )

            # 投影面を面色で塗りつぶし、他面に食い込んだのりしろを投影面の背面側へ隠す
            for face_info in render_dev.values():
                face_pix = [
                    canvas2d_to_pixel(self._to_canvas_2d(c[1], c[2]))
                    for c in face_info["coordinates"]
                ]
                if len(face_pix) >= 3:
                    draw.polygon(face_pix, fill=face_color)

        if not draw_tabs and render_dev:
            for face_info in render_dev.values():
                face_pix = [
                    canvas2d_to_pixel(self._to_canvas_2d(c[1], c[2]))
                    for c in face_info["coordinates"]
                ]
                if len(face_pix) >= 3:
                    draw.polygon(face_pix, fill=face_color)

        # ── 1. 大円／曲線描画ヘルパ（面の境界で自動クリップ＆二分探索補間） ──
        def draw_3d_polyline(vecs_3d: list[np.ndarray], color: tuple, width: int):
            if len(vecs_3d) < 2:
                return
            projected = [self._project_unit_vec(M_align @ v) for v in vecs_3d]
            for k in range(len(projected) - 1):
                p1 = projected[k]
                p2 = projected[k + 1]
                if p1 is None or p2 is None:
                    continue
                if p1[0] == p2[0]:
                    if p1[0] not in render_face_set:
                        continue
                    pt1 = world2d_to_pixel(p1[1], p1[2])
                    pt2 = world2d_to_pixel(p2[1], p2[2])
                    # 舟型等でラップアラウンドした極端な長線分を除外
                    if abs(pt1[0] - pt2[0]) < dymax_xsize * 0.4 and abs(pt1[1] - pt2[1]) < dymax_ysize * 0.4:
                        draw.line([pt1, pt2], fill=color, width=width)
                else:
                    f1, f2 = p1[0], p2[0]
                    if f1 not in render_face_set and f2 not in render_face_set:
                        continue
                    # 面の境界をまたぐ箇所：二分探索でそれぞれの面のギリギリ境界点まで伸ばす
                    va = M_align @ vecs_3d[k]
                    vb = M_align @ vecs_3d[k + 1]
                    lo_v, hi_v = va, vb
                    last_f1 = (p1[1], p1[2])
                    last_f2 = (p2[1], p2[2])
                    for _ in range(6):
                        mid_v = _normalize(lo_v + hi_v, lo_v)
                        pm = self._project_unit_vec(mid_v)
                        if pm is not None and pm[0] == f1:
                            lo_v = mid_v
                            last_f1 = (pm[1], pm[2])
                        elif pm is not None and pm[0] == f2:
                            hi_v = mid_v
                            last_f2 = (pm[1], pm[2])
                        else:
                            break
                    if f1 in render_face_set:
                        pt1a = world2d_to_pixel(p1[1], p1[2])
                        pt1b = world2d_to_pixel(last_f1[0], last_f1[1])
                        if abs(pt1a[0] - pt1b[0]) < dymax_xsize * 0.2:
                            draw.line([pt1a, pt1b], fill=color, width=width)
                    if f2 in render_face_set:
                        pt2a = world2d_to_pixel(last_f2[0], last_f2[1])
                        pt2b = world2d_to_pixel(p2[1], p2[2])
                        if abs(pt2a[0] - pt2b[0]) < dymax_xsize * 0.2:
                            draw.line([pt2a, pt2b], fill=color, width=width)

        # ── 2. 天球グリッド（緯経線）の直接ベクタ描画 ──
        if add_grid:
            grid_w = max(1, int(round(1.2 * res_factor)))
            major_w = max(2, int(round(2.0 * res_factor)))
            # 赤緯線 (Dec)
            for dec_g in range(-90 + lat_interval, 90, lat_interval):
                color = ((220, 120, 120) if dec_g == 0 else (205, 205, 205)) if not invert_colors else ((170, 85, 85) if dec_g == 0 else (70, 70, 70))
                lw = major_w if dec_g == 0 else grid_w
                ras = np.linspace(0.0, 360.0, 181)
                vecs = [_ra_dec_to_unit_vec(ra, dec_g) for ra in ras]
                draw_3d_polyline(vecs, color, lw)
            # 赤経線 (RA)
            for ra_g in range(0, 360, lon_interval):
                color = ((120, 140, 220) if ra_g in (0, 180) else (205, 205, 205)) if not invert_colors else ((120, 140, 220) if ra_g in (0, 180) else (70, 70, 70))
                lw = major_w if ra_g in (0, 180) else grid_w
                decs = np.linspace(-89.5, 89.5, 91)
                vecs = [_ra_dec_to_unit_vec(ra_g, dec) for dec in decs]
                draw_3d_polyline(vecs, color, lw)

        # ── 3. 星座線の直接ベクタ描画 ──
        if const_lines:
            line_w = max(1, int(round(1.6 * res_factor)))
            const_color = (110, 175, 235)
            for item in const_lines:
                if len(item) == 3:
                    name, v1, v2 = item
                    if allowed_norm is not None and name.strip().lower() not in allowed_norm:
                        continue
                else:
                    v1, v2 = item
                v1_arr = np.asarray(v1, dtype=float)
                v2_arr = np.asarray(v2, dtype=float)
                # 大円弧を補間
                vecs = []
                for t_step in np.linspace(0.0, 1.0, 28):
                    p = (1.0 - t_step) * v1_arr + t_step * v2_arr
                    norm = np.linalg.norm(p)
                    if norm > 1e-10:
                        vecs.append(p / norm)
                draw_3d_polyline(vecs, const_color, line_w)

        # ── 4. 折り目 ＆ 外周の切り取り線描画（前面レイヤー） ──
        if draw_border and render_dev:
            fold_color = (110, 110, 110) if invert_colors else (180, 180, 180)
            drawn_fold_edges = set()

            # 折り目（内部辺）を薄い線で描画しておくと組み立てやすい
            for occ_list in edge_groups_3d.values():
                for occ in occ_list:
                    if edge_counts_2d[occ["key_2d"]] >= 2 and occ["key_2d"] not in drawn_fold_edges:
                        drawn_fold_edges.add(occ["key_2d"])
                        p1_pix = canvas2d_to_pixel(occ["v1_c"])
                        p2_pix = canvas2d_to_pixel(occ["v2_c"])
                        draw.line([p1_pix, p2_pix], fill=fold_color, width=max(1, scaled_border_w // 2))

            # 外周の切り取り線
            for occurrences in edge_groups_3d.values():
                for occ in occurrences:
                    if edge_counts_2d[occ["key_2d"]] == 1:
                        p1_pix = canvas2d_to_pixel(occ["v1_c"])
                        p2_pix = canvas2d_to_pixel(occ["v2_c"])
                        draw.line([p1_pix, p2_pix], fill=border_color, width=scaled_border_w)

        # ── 5. 恒星の直接ベクタ描画（完全な正円） ──
        report(60, "恒星を投影・描画中...")
        label_candidates = []
        eligible_stars = [
            s for s in stars
            if not (only_preset and highlight_stars and s["id"] not in highlight_stars)
            and (s["id"] in highlight_stars or s["mag"] <= mag_limit)
        ]
        total_stars = max(1, len(eligible_stars))
        step_interval = max(1, total_stars // 10)
        for s_idx, star in enumerate(eligible_stars, start=1):
            is_highlight = star["id"] in highlight_stars
            if s_idx % step_interval == 0 or s_idx == total_stars:
                report(60 + int(20 * s_idx / total_stars), "恒星を投影・描画中...")

            v_sky = _ra_dec_to_unit_vec(star["ra"], star["dec"])
            v_rot = M_align @ v_sky
            proj = self._project_unit_vec(v_rot)
            if proj is None or proj[0] not in render_face_set:
                continue

            _, x2d, y2d = proj
            px, py = world2d_to_pixel(x2d, y2d)

            mag = float(star["mag"])
            # 等級に応じたピンホール穿孔向け正円半径（極付近でも一切歪まない）
            radius = compute_star_radius_px(mag, res_factor)
            draw.ellipse(
                [px - radius, py - radius, px + radius, py + radius],
                fill=star_color,
            )

            if is_highlight:
                r_hi = radius + max(2.2, 2.8 * res_factor)
                draw.ellipse(
                    [px - r_hi, py - r_hi, px + r_hi, py + r_hi],
                    outline=(220, 30, 30),
                    width=max(1, int(round(1.8 * res_factor))),
                )

            if is_highlight or (show_names and star["id"] in STAR_NAME_MAP):
                name = get_star_name(star["id"], fallback_hip=is_highlight)
                if name:
                    label_candidates.append((mag, is_highlight, px, py, radius, name))

        # ── 6. 恒星名・星座名テキストの直接描画（正像・反転ゼロ・重なり回避） ──
        report(82, "恒星名・星座名を配置中...")
        placed_boxes = []

        def overlaps(box):
            x0, y0, x1, y1 = box
            for bx0, by0, bx1, by1 in placed_boxes:
                if not (x1 < bx0 or x0 > bx1 or y1 < by0 or y0 > by1):
                    return True
            return False

        if label_candidates:
            font_size = max(13, int(round(16 * res_factor)))
            font = _load_japanese_font(font_size)
            stroke_w = max(1, int(round(2.0 * res_factor)))

            # ハイライト星・明るい星を優先して配置
            label_candidates.sort(key=lambda item: (0 if item[1] else 1, item[0]))

            for mag, is_highlight, px, py, radius, name in label_candidates:
                # テキストのバウンディングボックスサイズを計測
                tb = draw.textbbox((0, 0), name, font=font, stroke_width=stroke_w)
                tw = tb[2] - tb[0]
                th = tb[3] - tb[1]
                pad = max(3.0, 4.0 * res_factor)

                # 右上・右下・左上・左下の4候補から重ならない位置を選択
                offsets = [
                    (radius + pad, -th - pad * 0.4),
                    (radius + pad, pad * 0.4),
                    (-radius - pad - tw, -th - pad * 0.4),
                    (-radius - pad - tw, pad * 0.4),
                ]
                chosen_pos = None
                for dx, dy in offsets:
                    tx, ty = px + dx, py + dy
                    box = (tx - 2, ty - 2, tx + tw + 2, ty + th + 2)
                    if not overlaps(box):
                        chosen_pos = (tx, ty, box)
                        break

                if chosen_pos is None:
                    # すべて重なる場合でもハイライト星だけはデフォルト位置に描画
                    if is_highlight:
                        tx, ty = px + radius + pad, py - th - pad * 0.4
                        chosen_pos = (tx, ty, (tx, ty, tx + tw, ty + th))
                    else:
                        continue

                tx, ty, box = chosen_pos
                placed_boxes.append(box)
                text_color = ((255, 130, 130) if is_highlight else (200, 220, 255)) if invert_colors else ((180, 20, 20) if is_highlight else (15, 35, 110))
                draw.text(
                    (tx, ty),
                    name,
                    fill=text_color,
                    font=font,
                    stroke_width=stroke_w,
                    stroke_fill=(0, 0, 0) if invert_colors else (255, 255, 255),
                )

        # ── 7. 星座名テキストの直接描画 ──
        if show_constellation_names and const_lines:
            c_font_size = max(12, int(round(15 * res_factor)))
            c_font = _load_japanese_font(c_font_size)
            c_stroke = max(1, int(round(2.2 * res_factor)))
            const_centers = compute_constellation_centers(const_lines, allowed_consts)
            # 主要星座を優先して配置
            const_centers.sort(key=lambda c: -c["segment_count"])

            for cinfo in const_centers:
                v_rot = M_align @ cinfo["vec"]
                proj = self._project_unit_vec(v_rot)
                if proj is None or proj[0] not in render_face_set:
                    continue
                _, x2d, y2d = proj
                px, py = world2d_to_pixel(x2d, y2d)
                cname = cinfo["name"]

                tb = draw.textbbox((0, 0), cname, font=c_font, stroke_width=c_stroke)
                tw = tb[2] - tb[0]
                th = tb[3] - tb[1]
                shift = max(8.0, 10.0 * res_factor)
                shift2 = shift * 2.4

                offsets = [
                    (-tw / 2.0, -th / 2.0),
                    (-tw / 2.0, -th - shift),
                    (-tw / 2.0, shift),
                    (shift, -th / 2.0),
                    (-tw - shift, -th / 2.0),
                    (shift, -th - shift),
                    (-tw - shift, -th - shift),
                    (shift, shift),
                    (-tw - shift, shift),
                    (-tw / 2.0, -th - shift2),
                    (-tw / 2.0, shift2),
                    (shift2, -th / 2.0),
                    (-tw - shift2, -th / 2.0),
                    (shift2 * 0.8, -th - shift2 * 0.8),
                    (-tw - shift2 * 0.8, -th - shift2 * 0.8),
                    (shift2 * 0.8, shift2 * 0.8),
                    (-tw - shift2 * 0.8, shift2 * 0.8),
                ]
                chosen_pos = None
                for dx, dy in offsets:
                    tx, ty = px + dx, py + dy
                    box = (tx - 3, ty - 3, tx + tw + 3, ty + th + 3)
                    if not overlaps(box):
                        chosen_pos = (tx, ty, box)
                        break

                if chosen_pos is None:
                    continue

                tx, ty, box = chosen_pos
                placed_boxes.append(box)
                draw.text(
                    (tx, ty),
                    cname,
                    fill=(140, 200, 235) if invert_colors else (35, 115, 145),
                    font=c_font,
                    stroke_width=c_stroke,
                    stroke_fill=(0, 0, 0) if invert_colors else (255, 255, 255),
                )

        # ── 8. シート装飾（タイトル・縮尺・凡例・枠線） ──
        if decorate_sheet:
            report(90, "シート装飾を適用中...")
            im = decorate_unfolded_sheet(
                im,
                {
                    "mode": "stars",
                    "title": options.get("sheet_title", ""),
                    "preset_label": options.get("preset_label", ""),
                    "shape": self.shape,
                    "method": options.get("method", "canonical"),
                    "face_count": len(self.development_data),
                    "offset_lat": offset_lat,
                    "offset_lon": offset_lon,
                    "flip_vertical": flip_vertical,
                    "add_grid": add_grid,
                    "lat_interval": lat_interval,
                    "lon_interval": lon_interval,
                    "draw_tabs": draw_tabs,
                    "draw_border": draw_border,
                    "px_per_unit": px_scale,
                    "mag_limit": mag_limit,
                    "show_names": show_names,
                    "show_constellation_names": show_constellation_names,
                    "has_highlights": bool(highlight_stars),
                    "star_res_factor": res_factor,
                },
            )

        report(96, "画像を保存中...")
        save_image_high_quality(im, output_path)
        print(f"保存完了 (Direct Vector): {output_path}", flush=True)
        return np.array(im)
