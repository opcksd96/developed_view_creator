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
                    cache_valid = True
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
                'draw_border': params.get('border_width', 3) > 0,
                'border_width': params.get('border_width', 3),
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
            'draw_border': params.get('border_width', 3) > 0,
            'border_width': params.get('border_width', 3),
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
                ))
        sign = -1.0 if mirror_x else 1.0
        suppress = [set() for _ in groups]
        for key_3d, occs in occurrences.items():
            gis = {o[0] for o in occs if o[0] is not None}
            if len(gis) < 2:
                continue
            if any(o[3] == 'gore-segment' for o in occs):
                continue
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
        sheets = []
        for gi, g in enumerate(groups):
            subset = {fid: development_data[fid] for fid in g['face_ids']}
            sub_trans = {fid: transformations[fid] for fid in g['face_ids']
                         if fid in transformations}
            x_min, x_max, y_min, y_max = group_bbox_with_tabs(
                development_data, g['face_ids'],
                draw_tabs=draw_tabs, tab_width_ratio=tab_width_ratio,
                suppress_tab_edges=suppress[gi])
            span = max(x_max - x_min, y_max - y_min, 1e-6)
            pad = max(span * 0.025, 10.0 / max(px_per_unit, 1.0))
            plot_size_x = max((x_max - x_min) + 2.0 * pad, 1e-6)
            plot_size_y = max((y_max - y_min) + 2.0 * pad, 1e-6)
            sheet_path = f"{stem}_sheet{g['col']}_{g['row']}.png"
            opts = dict(image_processing_data)
            opts.update({
                'output_image_path': sheet_path,
                'plot_size_x': plot_size_x,
                'plot_size_y': plot_size_y,
                'plot_area_center_x': (x_min + x_max) / 2.0,
                'plot_area_center_y': (y_min + y_max) / 2.0,
                'dymax_xsize': max(50, int(round(plot_size_x * px_per_unit))),
                'dymax_ysize': max(50, int(round(plot_size_y * px_per_unit))),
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
        groups = partition_faces(
            development_data, cols, rows,
            draw_tabs=draw_tabs, tab_width_ratio=tab_width_ratio)
        if len(groups) <= 1:
            return
        report_progress(97, "分割シートを生成中...")
        stem, _ = os.path.splitext(output_path)
        suppress = self._tab_suppression_by_group(
            development_data, groups, mirror_x=vec_projector.mirror_x)
        px_scale = float(vec_projector.last_px_scale or 500.0)
        res_factor = float(vec_projector.last_res_factor or 1.0)
        full_x_sum = vec_projector.x_min + vec_projector.x_max
        sheets = []
        for gi, g in enumerate(groups):
            sheet_path = f"{stem}_sheet{g['col']}_{g['row']}.png"
            x_min, x_max, y_min, y_max = group_bbox_with_tabs(
                development_data, g['face_ids'],
                draw_tabs=draw_tabs, tab_width_ratio=tab_width_ratio,
                suppress_tab_edges=suppress[gi],
                mirror_x=vec_projector.mirror_x,
                full_x_sum=full_x_sum)
            span = max(x_max - x_min, y_max - y_min, 1e-6)
            pad = max(span * 0.025, 10.0 / max(px_scale, 1.0))
            canvas_bbox = (x_min - pad, x_max + pad, y_min - pad, y_max + pad)
            opts = dict(vec_options)
            opts.update({
                'output_image_path': sheet_path,
                'decorate_sheet': False,
                'progress_callback': None,
                'suppress_tab_edges': suppress[gi],
                'subset_face_ids': g['face_ids'],
                'canvas_bbox': canvas_bbox,
                'px_scale_override': px_scale,
                'res_factor_override': res_factor,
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
