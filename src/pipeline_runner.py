import os
import numpy as np
from PIL import Image

import src.image_processor.image_preparator as image_processor
from src.projection.projector import DymaxionProjector
from src.projection.vector_star_projector import VectorStarProjector
from src.utils.star_loader import get_hip_lookup_table, load_constellation_lines, load_hipparcos_stars
from src.utils.star_mapper import generate_equirectangular_star_map
from src.utils.star_presets import get_preset

# 新規追加コンポーネント
from src.projection.connection_graph_service import ConnectionGraphService
from src.projection.transformation_service import TransformationService
from src.projection.face_arrangement import arrange_faces_generalized, calculate_y_limits_generalized
from src.projection.face_partition import partition_faces, group_bbox, group_bbox_with_tabs

# Global caches for star data
_star_cache = None
_lookup_cache = None
_const_cache = None

class PipelineRunner:
    def __init__(self):
        self.star_map_cache_dir = ".cache/star_maps"
        os.makedirs(self.star_map_cache_dir, exist_ok=True)

    def _ensure_star_cache(self):
        global _star_cache, _lookup_cache, _const_cache
        if _star_cache is None:
            stars_path = './data/stars/hip_main.dat'
            const_path = './data/stars/constellationship.fab'
            _star_cache = load_hipparcos_stars(stars_path, mag_limit=6.5)
            _lookup_cache = get_hip_lookup_table(stars_path)
            _const_cache = load_constellation_lines(const_path, _lookup_cache)
        return {
            'stars': _star_cache,
            'lookup': _lookup_cache,
            'const_lines': _const_cache
        }

    def run(self, params):
        """
        Unified projection pipeline.
        """
        shape = params.get('shape', 'truncated_icosahedron')
        scale = params.get('scale', 300)
        speedup = params.get('speedup', 1)
        output_path = params.get('output', './output/output.png')
        progress_cb = params.get('progress_callback')

        def report_progress(pct: int, msg: str):
            if callable(progress_cb):
                try:
                    progress_cb(pct, msg)
                except Exception:
                    pass

        report_progress(5, "形状データを読み込み中...")
        
        offset_lat = params.get('offset_lat', 0.0)
        offset_lon = params.get('offset_lon', 0.0)
        flip_vertical = params.get('flip_vertical', False)
        
        method = params.get('method', 'canonical')
        # 配置アルゴリズム3種 (random_walk / bfs / canonical) への統一に伴い、
        # ペパクラ制限は method == 'canonical' のときのみ有効化する
        papercraft = (method == 'canonical') if params.get('papercraft') is None else bool(params.get('papercraft'))
        
        # 1. Load shape data using ConnectionGraphService (JSON loaded)
        graph = ConnectionGraphService.get_or_create_graph(shape)
        
        import pickle
        cache_dir = ".cache"
        os.makedirs(cache_dir, exist_ok=True)
        gore_segments = max(3, min(72, int(params.get('gore_segments', 12) or 12)))
        gore_suffix = f"_gores_{gore_segments}" if shape == 'gores' else ""
        pc_suffix = "_pc" if papercraft else ""
        cache_file = os.path.join(cache_dir, f"cache_dev_{shape}_{method}{gore_suffix}{pc_suffix}.pkl")

        expected_faces = gore_segments if shape == 'gores' else len(graph.faces)
        cache_valid = False
        if os.path.exists(cache_file):
            try:
                with open(cache_file, 'rb') as f:
                    cache_data = pickle.load(f)
                    development_data = cache_data['development_data']
                    transformations = cache_data['transformations']
                if len(development_data) == expected_faces and len(transformations) == expected_faces:
                    # 多面体キャッシュが外表面向き (dot(ex x ey, n_out) > 0) であることも検証し、
                    # 旧バージョンの裏返し（左右反転）キャッシュが残っていれば自動再構築する
                    orientation_ok = True
                    if shape != 'gores':
                        for fid, tr in transformations.items():
                            if fid not in development_data:
                                continue
                            R = np.array(tr['rotation_matrix'], dtype=float)
                            t = np.array(tr['translation_vector'], dtype=float)
                            c2d = np.array([
                                development_data[fid]['center'][0],
                                development_data[fid]['center'][1],
                                0.0,
                            ])
                            c3d = (c2d - t) @ R
                            if float(np.dot(np.cross(R[0], R[1]), c3d)) < 0.0:
                                orientation_ok = False
                                break
                    if orientation_ok:
                        cache_valid = True
                    else:
                        print(
                            f"[Cache] Inverted face orientation detected in {cache_file}. Rebuilding...",
                            flush=True,
                        )
                else:
                    print(
                        f"[Cache] Invalid face count in {cache_file}: "
                        f"got {len(development_data)}/{expected_faces}. Rebuilding...",
                        flush=True,
                    )
            except Exception as e:
                print(f"[Cache] Failed to load {cache_file}: {e}. Rebuilding...", flush=True)

        if not cache_valid:
            report_progress(12, "展開レイアウトを計算中...")
            if shape == 'gores':
                from src.shape_generator.gore_generator import GoreShapeData
                globe_shape_data = GoreShapeData(segments=gore_segments)
                development_data = globe_shape_data.generate_gores(segments=gore_segments)
            else:
                avg_r = np.mean([
                    np.linalg.norm(np.mean([graph.vertices[v] for v in face], axis=0))
                    for face in graph.faces.values()
                ])
                y_limits = calculate_y_limits_generalized(avg_r)
                
                inner_radii = {}
                for face_id, face in graph.faces.items():
                    n = len(face)
                    if n not in inner_radii:
                        pts = [graph.vertices[v] for v in face]
                        center = np.mean(pts, axis=0)
                        face_radius = np.linalg.norm(pts[0] - center)
                        inner_radii[n] = face_radius * np.cos(np.pi / n)
                        
                development_data = arrange_faces_generalized(
                    graph,
                    method=method,
                    y_limits=y_limits,
                    papercraft=papercraft,
                    inner_radii=inner_radii
                )
                
            if shape == 'gores':
                transformations = globe_shape_data.get_transformations()
            else:
                transformations = TransformationService.calculate_face_transformations(graph, development_data)
            
            with open(cache_file, 'wb') as f:
                pickle.dump({'transformations': transformations, 'development_data': development_data}, f)

        class DummyGlobe: pass
        globe_shape_data = DummyGlobe()
        globe_shape_data.projection_data = {f: {'vertices2d': {}} for f in development_data.keys()}
        for face_index, face_info in development_data.items():
            for v_idx, vx, vy in face_info['coordinates']:
                globe_shape_data.projection_data[face_index]['vertices2d'][v_idx] = {'x': vx, 'y': vy, 'z': 0.0}

        # ── 1. プラネタリウム（星図）モード：直接ベクタ投影 ──
        is_star_chart = params.get('star_chart', False)
        grid_enabled = params.get('add_grid', False)
        decorate_sheet = params.get('decorate_sheet', True)
        sheet_title = params.get('sheet_title', '')

        border_width = params.get('border_width', 3)
        draw_border = (
            (border_width > 0)
            if params.get('draw_border') is None
            else bool(params.get('draw_border'))
        )

        if is_star_chart:
            report_progress(20, "星表データを準備中...")
            cache_data = self._ensure_star_cache()
            preset_name = params.get('preset')
            active_preset = get_preset(preset_name) if preset_name else None

            vec_options = {
                'output_image_path': output_path,
                'offset_lat': offset_lat,
                'offset_lon': offset_lon,
                'mag_limit': params.get('mag_limit', 2.5),
                'show_names': params.get('show_names', False),
                'show_constellation_names': params.get('show_constellation_names', False),
                'name_limit': params.get('name_limit', 2.0),
                'only_preset': params.get('only_preset', False),
                'invert_colors': params.get('invert_star', False),
                'highlight_stars': active_preset['stars'] if active_preset else [],
                'filter_constellations': active_preset['constellations'] if active_preset and 'constellations' in active_preset else None,
                'preset_label': active_preset['label'] if active_preset else '',
                'add_grid': grid_enabled,
                'lat_interval': params.get('lat_interval', 10),
                'lon_interval': params.get('lon_interval', 15),
                'quality': params.get('quality', 'medium'),
                'scale': scale,
                'method': method,
                'draw_border': draw_border,
                'border_width': border_width,
                'draw_tabs': not params.get('no_tabs', False),
                'tab_width_ratio': params.get('tab_width', 0.15) if shape != 'gores' else 0.05,
                'flip_vertical': flip_vertical,
                'decorate_sheet': decorate_sheet,
                'sheet_title': sheet_title,
                'progress_callback': progress_cb,
            }
            vec_projector = VectorStarProjector(transformations, development_data, shape=shape)
            vec_projector.project(cache_data['stars'], cache_data['const_lines'], vec_options)
            self._render_split_sheets_star(
                params, vec_options, vec_projector, development_data,
                cache_data, output_path, report_progress)
            report_progress(100, "生成完了")
            return output_path

        # ── 2. 地球儀（地図画像）モード：ラスタ・バックワード投影 ──
        report_progress(20, "地図画像を準備中...")
        input_im = self.get_base_map_only(params, apply_rotation=False)

        # ロドリゲス回転の計算 (TransformationService利用)
        direct_rot_matrix = TransformationService.calculate_rodrigues_rotation(
            development_data, transformations, offset_lat, offset_lon
        )

        # ── 2. グリッド描画（回転前） ──
        image_processing_data = image_processor.prepare_image_processing(
            globe_shape_data, "", output_path, scale, speedup,
            add_grid=grid_enabled, 
            lat_interval=params.get('lat_interval', 10), 
            lon_interval=params.get('lon_interval', 15),
            input_image=input_im,
            development_data=development_data
        )
        
        image_processing_data.update({
            'draw_border': draw_border,
            'border_width': border_width,
            'draw_tabs': not params.get('no_tabs', False),
            'tab_width_ratio': params.get('tab_width', 0.15) if shape != 'gores' else 0.05,
            'direct_rot_matrix': direct_rot_matrix,
            'flip_vertical': flip_vertical,
            'rotate_pole_lat': None,
            'rotate_pole_lon': None,
            'star_chart': is_star_chart,
            'decorate_sheet': decorate_sheet,
            'sheet_title': sheet_title,
            'shape': shape,
            'method': method,
            'offset_lat': offset_lat,
            'offset_lon': offset_lon,
            'lat_interval': params.get('lat_interval', 10),
            'lon_interval': params.get('lon_interval', 15),
            'progress_callback': progress_cb,
        })

        projector = DymaxionProjector(transformations, 1.0)
        projector.project(image_processing_data['im'], image_processing_data, development_data)
        self._render_split_sheets_globe(
            params, image_processing_data, transformations, development_data,
            output_path, report_progress)
        report_progress(100, "生成完了")
        return output_path


    @staticmethod
    def _gore_band_split(development_data, cols, rows):
        """舟型を経度方向の列 × 緯度帯の行に割る。

        舟型の面は極から極まで伸びるため、面の重心による行分割では
        縦に割れない。そこで面そのものを緯度線で切り分ける
        （2行なら赤道、3行なら ±30°、4行なら 0°/±45°）。
        戻り値: (帯面の development_data, groups, 帯面id→元面id)
        """
        gore_ids = sorted(
            development_data.keys(),
            key=lambda fid: development_data[fid]['center'][0])
        # 列: 舟を左から連続した塊に分ける（枚数をなるべく均等に）
        col_of = {}
        base, rem = divmod(len(gore_ids), cols)
        idx = 0
        for c in range(cols):
            take = base + (1 if c < rem else 0)
            for fid in gore_ids[idx:idx + take]:
                col_of[fid] = c
            idx += take

        synth_ids = {}
        next_synth = [-1]

        def synth_id(edge_key, lat_b):
            key = (edge_key, round(lat_b, 4))
            if key not in synth_ids:
                synth_ids[key] = next_synth[0]
                next_synth[0] -= 1
            return synth_ids[key]

        def clip(poly, y_bound, lat_b, keep_below):
            """Sutherland–Hodgman で y 境界にクリップする。"""
            if not poly:
                return poly
            out = []
            n = len(poly)
            for i in range(n):
                cur = poly[i]
                prv = poly[i - 1]
                cur_in = cur[2] <= y_bound + 1e-9 if keep_below else cur[2] >= y_bound - 1e-9
                prv_in = prv[2] <= y_bound + 1e-9 if keep_below else prv[2] >= y_bound - 1e-9
                if cur_in != prv_in:
                    t = (y_bound - prv[2]) / (cur[2] - prv[2])
                    if t <= 1e-9:
                        # 境界上の既存頂点そのもの（頂点idを保ち、
                        # 隣の帯と辺キーを一致させる）
                        out.append([prv[0], prv[1], y_bound])
                    elif t >= 1.0 - 1e-9:
                        out.append([cur[0], cur[1], y_bound])
                    else:
                        ix = prv[1] + t * (cur[1] - prv[1])
                        edge_key = tuple(sorted((int(prv[0]), int(cur[0]))))
                        out.append([synth_id(edge_key, lat_b), ix, y_bound])
                if cur_in:
                    out.append(cur)
            return out

        band_dev = {}
        orig_map = {}
        groups_map = {}
        for fid in gore_ids:
            finfo = development_data[fid]
            scale_fact = float(finfo.get('scale_fact', 2.0 / 180.0))
            coords = [[c[0], float(c[1]), float(c[2])]
                      for c in finfo['coordinates']]
            for b in range(rows):
                lat_hi = 90.0 - 180.0 * b / rows
                lat_lo = 90.0 - 180.0 * (b + 1) / rows
                poly = clip(coords, lat_hi * scale_fact, lat_hi, True)
                poly = clip(poly, lat_lo * scale_fact, lat_lo, False)
                # 連続する重複点を除去
                dedup = []
                for p in poly:
                    if not dedup or abs(p[1] - dedup[-1][1]) > 1e-9 or abs(p[2] - dedup[-1][2]) > 1e-9:
                        dedup.append(p)
                if len(dedup) > 1 and abs(dedup[0][1] - dedup[-1][1]) <= 1e-9 and abs(dedup[0][2] - dedup[-1][2]) <= 1e-9:
                    dedup.pop()
                if len(dedup) < 3:
                    continue
                band_fid = int(fid) * 10 + b
                new_info = dict(finfo)
                new_info['coordinates'] = dedup
                new_info['center'] = [
                    sum(p[1] for p in dedup) / len(dedup),
                    sum(p[2] for p in dedup) / len(dedup),
                ]
                band_dev[band_fid] = new_info
                orig_map[band_fid] = fid
                groups_map.setdefault((col_of[fid], b), []).append(band_fid)

        groups = [
            {'col': c, 'row': r, 'face_ids': sorted(members)}
            for (c, r), members in sorted(groups_map.items(),
                                          key=lambda kv: (kv[0][1], kv[0][0]))
        ]
        return band_dev, groups, orig_map

    @staticmethod
    def _tab_suppression_by_group(development_data, groups, mirror_x=False):
        """分割境界の辺について、のりしろを片側だけに寄せるための抑制集合。

        グループをまたぐ辺は両シートにのりしろが出てしまうため、
        印刷面で右側にある面ののりしろを残し、反対側を抑制する
        （左右がほぼ同じ辺は下側を残す）。舟型は既に右側ルールで
        片側化されているので対象外。
        """
        face_group = {}
        for gi, g in enumerate(groups):
            for fid in g['face_ids']:
                face_group[fid] = gi
        occurrences = {}
        for fid, finfo in development_data.items():
            coords = finfo['coordinates']
            n = len(coords)
            for i in range(n):
                c1, c2 = coords[i], coords[(i + 1) % n]
                key_3d = tuple(sorted((int(c1[0]), int(c2[0]))))
                occurrences.setdefault(key_3d, []).append((
                    face_group.get(fid),
                    (float(c1[1]) + float(c2[1])) / 2,
                    (float(c1[2]) + float(c2[2])) / 2,
                    finfo.get('type'),
                    abs(float(c1[2]) - float(c2[2])),
                    float(finfo['center'][1]),
                ))
        sign = -1.0 if mirror_x else 1.0
        suppress = [set() for _ in groups]
        for key_3d, occs in occurrences.items():
            gis = {o[0] for o in occs if o[0] is not None}
            if len(gis) < 2:
                continue
            if any(o[3] == 'gore-segment' for o in occs):
                # 舟型の縦辺は右側ルールで既に片側化されている。
                # 緯度帯の境界（水平辺）だけ、下側の帯にのりしろを残す
                if not all(o[4] < 1e-9 for o in occs):
                    continue
                keeper = min(occs, key=lambda o: o[5])
            else:
                keeper = max(occs, key=lambda o: (sign * o[1], -o[2]))
            for o in occs:
                if o[0] is not None and o[0] != keeper[0]:
                    suppress[o[0]].add(key_3d)
        return suppress

    @staticmethod
    def _split_grid(params):
        cols = max(1, min(4, int(params.get('split_cols', 1) or 1)))
        rows = max(1, min(4, int(params.get('split_rows', 1) or 1)))
        return cols, rows

    def _render_split_sheets_globe(self, params, image_processing_data,
                                   transformations, development_data,
                                   output_path, report_progress):
        """面グループごとに分割シートをレンダリングする（地球儀モード）。"""
        cols, rows = self._split_grid(params)
        if cols == 1 and rows == 1:
            return
        draw_tabs = bool(image_processing_data.get('draw_tabs', True))
        tab_width_ratio = float(image_processing_data.get('tab_width_ratio', 0.15))
        orig_map = None
        if image_processing_data.get('shape') == 'gores' and rows > 1:
            development_data, groups, orig_map = self._gore_band_split(
                development_data, cols, rows)
        else:
            groups = partition_faces(
                development_data, cols, rows,
                draw_tabs=draw_tabs, tab_width_ratio=tab_width_ratio)
        if len(groups) <= 1:
            return
        report_progress(97, "分割シートを生成中...")
        px_per_unit = (image_processing_data['dymax_xsize']
                       / image_processing_data['plot_size_x'])
        stem, _ = os.path.splitext(output_path)
        suppress = self._tab_suppression_by_group(development_data, groups)
        # 全シートのキャンバス寸法を先に算出し、全シート共通の参照長辺で縁取り線幅を統一する
        sheet_specs = []
        for gi, g in enumerate(groups):
            x_min, x_max, y_min, y_max = group_bbox_with_tabs(
                development_data, g['face_ids'],
                draw_tabs=draw_tabs, tab_width_ratio=tab_width_ratio,
                suppress_tab_edges=suppress[gi])
            span = max(x_max - x_min, y_max - y_min, 1e-6)
            pad = max(span * 0.025, 10.0 / max(px_per_unit, 1.0))
            plot_size_x = max((x_max - x_min) + 2.0 * pad, 1e-6)
            plot_size_y = max((y_max - y_min) + 2.0 * pad, 1e-6)
            dymax_xsize = max(50, int(round(plot_size_x * px_per_unit)))
            dymax_ysize = max(50, int(round(plot_size_y * px_per_unit)))
            sheet_specs.append((gi, g, x_min, x_max, y_min, y_max, plot_size_x, plot_size_y, dymax_xsize, dymax_ysize))

        border_ref_px = max(max(s[8], s[9]) for s in sheet_specs)
        sheets = []
        for gi, g, x_min, x_max, y_min, y_max, plot_size_x, plot_size_y, dymax_xsize, dymax_ysize in sheet_specs:
            subset = {fid: development_data[fid] for fid in g['face_ids']}
            if orig_map is not None:
                sub_trans = {fid: transformations[orig_map[fid]]
                             for fid in g['face_ids']
                             if orig_map[fid] in transformations}
            else:
                sub_trans = {fid: transformations[fid] for fid in g['face_ids']
                             if fid in transformations}
            sheet_path = f"{stem}_sheet{g['col']}_{g['row']}.png"
            opts = dict(image_processing_data)
            opts.update({
                'output_image_path': sheet_path,
                'plot_size_x': plot_size_x,
                'plot_size_y': plot_size_y,
                'plot_area_center_x': (x_min + x_max) / 2.0,
                'plot_area_center_y': (y_min + y_max) / 2.0,
                'dymax_xsize': dymax_xsize,
                'dymax_ysize': dymax_ysize,
                'border_ref_px': border_ref_px,
                'decorate_sheet': False,
                'progress_callback': None,
                'suppress_tab_edges': suppress[gi],
            })
            DymaxionProjector(sub_trans, 1.0).project(
                image_processing_data['im'], opts, subset)
            sheets.append({
                'file': os.path.basename(sheet_path),
                'col': g['col'], 'row': g['row'],
                'px_per_unit': opts['dymax_xsize'] / plot_size_x,
            })
        params['_sheet_files'] = sheets

    def _render_split_sheets_star(self, params, vec_options, vec_projector,
                                  development_data, cache_data,
                                  output_path, report_progress):
        """面グループごとに分割シートをレンダリングする（星図モード）。"""
        cols, rows = self._split_grid(params)
        if cols == 1 and rows == 1:
            return
        draw_tabs = bool(vec_options.get('draw_tabs', True))
        tab_width_ratio = float(vec_options.get('tab_width_ratio', 0.15))
        if vec_projector.is_gores and rows > 1:
            from src.projection.vector_star_projector import VectorStarProjector
            band_dev, groups, orig_map = self._gore_band_split(
                development_data, cols, rows)
            band_trans = {fid: vec_projector.transformations[orig_map[fid]]
                          for fid in band_dev
                          if orig_map[fid] in vec_projector.transformations}
            development_data = band_dev
            band_projector = VectorStarProjector(
                band_trans, band_dev, shape='gores')
            band_projector.last_px_scale = vec_projector.last_px_scale
            band_projector.last_res_factor = vec_projector.last_res_factor
            band_projector.mirror_x = vec_projector.mirror_x
            vec_projector = band_projector
        else:
            groups = partition_faces(
                development_data, cols, rows,
                draw_tabs=draw_tabs, tab_width_ratio=tab_width_ratio)
        if len(groups) <= 1:
            return
        report_progress(97, "分割シートを生成中...")
        stem, _ = os.path.splitext(output_path)
        suppress = self._tab_suppression_by_group(
            development_data, groups, mirror_x=vec_projector.mirror_x)
        from src.utils.pdf_exporter import A4_PRINTABLE_HEIGHT_MM, A4_PRINTABLE_WIDTH_MM

        px_scale = float(vec_projector.last_px_scale or 500.0)
        full_x_sum = vec_projector.x_min + vec_projector.x_max
        raw_bboxes = []
        for gi, g in enumerate(groups):
            x_min, x_max, y_min, y_max = group_bbox_with_tabs(
                development_data, g['face_ids'],
                draw_tabs=draw_tabs, tab_width_ratio=tab_width_ratio,
                suppress_tab_edges=suppress[gi],
                mirror_x=vec_projector.mirror_x,
                full_x_sum=full_x_sum)
            span = max(x_max - x_min, y_max - y_min, 1e-6)
            pad = max(span * 0.025, 10.0 / max(px_scale, 1.0))
            canvas_bbox = (x_min - pad, x_max + pad, y_min - pad, y_max + pad)
            raw_bboxes.append((gi, g, canvas_bbox))

        # build_sheet_pdf_bytes と同じ全シート共通 A4 印刷スケール (mm/unit) を求め、
        # 分割しても印刷上の穿孔ドット径・線幅・文字サイズが肥大化しないようにする。
        # また、分割によってシート解像度が下がりすぎないよう A4 長辺相当 >= 2000px を確保する。
        mm_per_unit = None
        for _gi, _g, bbox in raw_bboxes:
            uw = max(bbox[1] - bbox[0], 1e-6)
            uh = max(bbox[3] - bbox[2], 1e-6)
            pw = A4_PRINTABLE_WIDTH_MM if uw >= uh else A4_PRINTABLE_HEIGHT_MM
            ph = A4_PRINTABLE_HEIGHT_MM if uw >= uh else A4_PRINTABLE_WIDTH_MM
            fit = min(pw / uw, ph / uh)
            mm_per_unit = fit if mm_per_unit is None else min(mm_per_unit, fit)

        quality_min_a4_px = {
            "preview": 1000.0,
            "low": 1600.0,
            "medium": 2200.0,
            "high": 3200.0,
        }.get(vec_options.get("quality", "medium"), 2200.0)
        cur_a4_long_px = px_scale * (A4_PRINTABLE_WIDTH_MM / max(mm_per_unit, 1e-6))
        sheet_px_scale = px_scale
        if cur_a4_long_px < quality_min_a4_px:
            sheet_px_scale = px_scale * (quality_min_a4_px / max(cur_a4_long_px, 1e-6))
        # 極端なメモリ消費を避けるためシート最大辺を 4500px 以下に抑える
        max_unit_dim = max(
            max(bbox[1] - bbox[0], bbox[3] - bbox[2]) for _gi, _g, bbox in raw_bboxes
        )
        if max_unit_dim * sheet_px_scale > 4500.0:
            sheet_px_scale = 4500.0 / max(max_unit_dim, 1e-6)

        sheet_a4_long_px = sheet_px_scale * (A4_PRINTABLE_WIDTH_MM / max(mm_per_unit, 1e-6))
        sheet_res_factor = sheet_a4_long_px / 2000.0
        border_ref_px = sheet_a4_long_px

        sheets = []
        for gi, g, canvas_bbox in raw_bboxes:
            sheet_path = f"{stem}_sheet{g['col']}_{g['row']}.png"
            opts = dict(vec_options)
            opts.update({
                'output_image_path': sheet_path,
                'decorate_sheet': False,
                'progress_callback': None,
                'suppress_tab_edges': suppress[gi],
                'subset_face_ids': g['face_ids'],
                'canvas_bbox': canvas_bbox,
                'px_scale_override': sheet_px_scale,
                'res_factor_override': sheet_res_factor,
                'border_ref_px': border_ref_px,
            })
            vec_projector.project(cache_data['stars'], cache_data['const_lines'], opts)
            with Image.open(sheet_path) as im:
                img_w = im.size[0]
            actual_px_per_unit = img_w / max(canvas_bbox[1] - canvas_bbox[0], 1e-6)
            sheets.append({
                'file': os.path.basename(sheet_path),
                'col': g['col'], 'row': g['row'],
                'px_per_unit': actual_px_per_unit,
            })
        params['_sheet_files'] = sheets

    def get_base_map_only(self, params, apply_rotation=True):
        is_star_chart = params.get('star_chart', False)
        input_im = params.get('input_image_object')
        w = params.get('star_res_width', 2000)
        h = params.get('star_res_height', 1000)
        offset_lat = params.get('offset_lat', 0.0)
        offset_lon = params.get('offset_lon', 0.0)
        preset_name = params.get('preset')

        if is_star_chart:
            if input_im is None:
                input_image_path = params.get('input')
                if input_image_path and os.path.exists(input_image_path):
                    input_im = Image.open(input_image_path).convert('RGB')

            from src.utils.star_mapper import generate_vector_star_preview
            cache_data = self._ensure_star_cache()
            from src.utils.star_presets import get_preset
            active_preset = get_preset(preset_name) if preset_name else None
            
            vec_options = {
                'offset_lat': offset_lat if apply_rotation else 0.0,
                'offset_lon': offset_lon if apply_rotation else 0.0,
                'mag_limit': params.get('mag_limit', 1.5),
                'show_names': params.get('show_names', False),
                'show_constellation_names': params.get('show_constellation_names', False),
                'only_preset': params.get('only_preset', False),
                'name_limit': params.get('name_limit', 1.5),
                'add_grid': params.get('add_grid', False),
                'lat_interval': params.get('lat_interval', 10),
                'lon_interval': params.get('lon_interval', 15),
                'highlight_stars': active_preset['stars'] if active_preset else [],
                'filter_constellations': active_preset['constellations'] if active_preset and 'constellations' in active_preset else None,
                'background_image': input_im,
                'star_chart': True
            }
            input_im = generate_vector_star_preview(cache_data['stars'], cache_data['const_lines'], vec_options, width=w, height=h)
            if params.get('invert_star', False):
                from PIL import ImageOps
                input_im = ImageOps.invert(input_im.convert('RGB'))
            
        else:
            if input_im is None:
                input_image_path = params.get('input')
                if input_image_path and os.path.exists(input_image_path):
                    input_im = Image.open(input_image_path).convert('RGB')
                else:
                    default_path = './input/publicdomainq-0021614hdq.jpg.pagespeed.ce.9U8YWjFlYY.jpg'
                    if os.path.exists(default_path):
                        input_im = Image.open(default_path).convert('RGB')
                    else:
                        raise FileNotFoundError(f"Input image not found: {input_image_path}")
            
            if apply_rotation and (offset_lat != 0 or offset_lon != 0):
                from src.utils.star_mapper import rotate_equirectangular_image
                input_im = rotate_equirectangular_image(input_im, offset_lat, offset_lon)
            
        return input_im

    def pregenerate_presets(self):
        global _star_cache, _lookup_cache, _const_cache
        self._ensure_star_cache()
        
        print("--- Pre-generating Global Star Maps (2D Base Only) ---")
        mags = [2.5, 4.0, 6.0]
        for m in mags:
            key = f"starmap_global_mag{m}_2000x1000.png"
            path = os.path.join(self.star_map_cache_dir, key)
            if not os.path.exists(path):
                print(f"Pre-generating: {key}")
                filtered = [s for s in _star_cache if s['mag'] <= m]
                options = {'star_chart': True, 'show_names': False}
                from src.utils.star_mapper import generate_equirectangular_star_map
                im = generate_equirectangular_star_map(filtered, _const_cache, options, width=2000, height=1000)
                im.save(path)
