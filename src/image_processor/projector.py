
import matplotlib.path as mpath
import numpy as np
from PIL import Image, ImageDraw


class DymaxionProjector:
    """
    Part 3: 変換行列とベクトルを用いて、ベクトル化されたバックワード・プロジェクションを実行するクラス。
    境界線および「のりしろ」の描画機能付き。
    """
    def __init__(self, transformations, earth_radius):
        self.transformations = transformations
        self.earth_radius = earth_radius

    def project(self, im, options, development_data=None):
        output_path = options['output_image_path']
        xsize, ysize = im.size
        projection_type = options.get('projection', 'equirectangular')
        
        # Plotting parameters
        plot_size_x = options.get('plot_size_x', 20)
        plot_size_y = options.get('plot_size_y', 20)
        dymax_xsize = options.get('dymax_xsize', 2000)
        dymax_ysize = options.get('dymax_ysize', 2000)
        plot_area_center_x = options.get('plot_area_center_x', 0)
        plot_area_center_y = options.get('plot_area_center_y', 0)

        # Create output buffer (RGBA)
        # 背景色を設定 (デフォルトは白)
        bg_color = options.get('bg_color', (255, 255, 255))
        bg_rgb = bg_color[:3]
        draw_border = options.get('draw_border', True)
        border_width = options.get('border_width', 3)
        border_color = options.get('border_color', (0, 0, 0, 255))

        # New options for tabs
        draw_tabs = options.get('draw_tabs', True)
        tab_width_ratio = options.get('tab_width_ratio', 0.15) # Width of tab relative to edge
        tab_color = (200, 200, 200, 255) # Light gray for glue tabs

        input_array = np.array(im)
        
        x_indices = np.arange(dymax_xsize)
        y_indices = np.arange(dymax_ysize)
        xv, yv = np.meshgrid(x_indices, y_indices)
        
        scale = dymax_xsize / plot_size_x
        plane_x = ((xv - dymax_xsize / 2) / dymax_xsize) * plot_size_x + plot_area_center_x
        # 2D平面のY軸を数学的に正しい向き(上向き正)に修正
        plane_y = ((dymax_ysize / 2 - yv) / dymax_ysize) * plot_size_y + plot_area_center_y

        def plane_to_pixel(v):
            px = int((v[0] - plot_area_center_x) * scale + dymax_xsize / 2)
            # 修正した上向きY軸に合わせてピクセル変換を修正
            py = int(dymax_ysize / 2 - (v[1] - plot_area_center_y) * scale)
            return px, py

        edge_counts_2d = {}
        edge_groups_3d = {} # Store pairs of corresponding cut edges
        if (draw_border or draw_tabs) and development_data:
            def get_2d_key(v1, v2):
                v1 = (round(v1[0], 6), round(v1[1], 6))
                v2 = (round(v2[0], 6), round(v2[1], 6))
                return tuple(sorted((v1, v2)))

            # Step 1: Analyze edges
            for face_id, face_info in development_data.items():
                coords = face_info['coordinates']
                center_2d = np.array(face_info['center'])
                n = len(coords)
                for i in range(n):
                    v1_id, v1_x, v1_y = coords[i]
                    v2_id, v2_x, v2_y = coords[(i + 1) % n]
                    v1_2d, v2_2d = (v1_x, v1_y), (v2_x, v2_y)
                    
                    key_2d = get_2d_key(v1_2d, v2_2d)
                    edge_counts_2d[key_2d] = edge_counts_2d.get(key_2d, 0) + 1
                    
                    # Track 3D edge identity for cut matching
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

        # Step 2: Draw tabs behind projected faces
        base_im = Image.new('RGBA', (dymax_xsize, dymax_ysize), (*bg_rgb, 255))
        if draw_tabs and development_data:
            tab_draw = ImageDraw.Draw(base_im)
            drawn_tabs_3d = set()
            for key_3d, occurrences in edge_groups_3d.items():
                for occ in occurrences:
                    if edge_counts_2d[occ['key_2d']] == 1 and key_3d not in drawn_tabs_3d:
                        finfo = occ['face_info']
                        v1, v2 = np.array(occ['v1_2d']), np.array(occ['v2_2d'])
                        # 舟型（gore-segment）の場合、片側（右側）にだけ描画して重なりを防ぐ
                        if finfo.get('type') == 'gore-segment':
                            # 2D上の配置順から判断（中心軸より右にある辺なら描画）
                            mid_x = (v1[0] + v2[0]) / 2
                            layout_center_x = finfo.get('layout_center_lon', 0) * finfo.get('scale_fact', 1.0)
                            if mid_x < layout_center_x:
                                continue

                        drawn_tabs_3d.add(key_3d)
                        
                        # Calculate tab geometry
                        vec = v2 - v1
                        vec_len = np.linalg.norm(vec)
                        if vec_len < 1e-8:
                            continue
                        vec_unit = vec / vec_len
                        
                        # Normal vector pointing outward
                        mid = (v1 + v2) / 2
                        out_dir = mid - occ['center_2d']
                        normal = np.array([-vec_unit[1], vec_unit[0]])
                        if np.dot(normal, out_dir) < 0:
                            normal = -normal
                        
                        # Tab vertices in 2D
                        tab_h = vec_len * tab_width_ratio
                        tab_taper = tab_h * 0.5
                        
                        t1 = v1 + normal * tab_h + vec_unit * tab_taper
                        t2 = v2 + normal * tab_h - vec_unit * tab_taper
                        
                        p1_pix = plane_to_pixel(v1)
                        p2_pix = plane_to_pixel(v2)
                        t1_pix = plane_to_pixel(t1)
                        t2_pix = plane_to_pixel(t2)
                        
                        # Draw tab polygon
                        tab_draw.polygon([p1_pix, t1_pix, t2_pix, p2_pix], fill=tab_color, outline=border_color)

        output_image = np.array(base_im)

        print("投影計算を開始します (ベクトル化)...", flush=True)

        for face_id in self.transformations.keys():
            print(f"面 {face_id:02d} を処理中...", end='\r', flush=True)
            trans = self.transformations[face_id]
            rot_matrix = trans['rotation_matrix']
            trans_vector = trans['translation_vector']
            
            if development_data and face_id in development_data:
                face_info = development_data[face_id]
                face_coords = face_info['coordinates']
                poly_verts = np.array([[c[1], c[2]] for c in face_coords])
            else:
                continue

            path = mpath.Path(poly_verts)
            points = np.vstack((plane_x.flatten(), plane_y.flatten())).T
            mask = path.contains_points(points).reshape(dymax_ysize, dymax_xsize)
            
            if not np.any(mask):
                continue
                
            p2d_x = plane_x[mask]
            p2d_y = plane_y[mask]
            
            p2d_z = np.zeros_like(p2d_x)
            p2d_centered = np.stack([p2d_x, p2d_y, p2d_z], axis=-1) - trans_vector
            p3d = p2d_centered @ rot_matrix
            norms = np.linalg.norm(p3d, axis=-1, keepdims=True)
            p3d_unit = p3d / norms
            
            # Apply texture rotation if specified
            if options.get('direct_rot_matrix') is not None:
                # Direct Rz@Ry matrix (from globe offset without preset) - same convention as preview
                p3d_unit = p3d_unit @ options['direct_rot_matrix']
            elif options.get('rotate_pole_lat') is not None and options.get('rotate_pole_lon') is not None \
                    and options['rotate_pole_lat'] != 'direct':
                from src.shape_generator.modifier import get_rotation_matrix_to_pole
                # rot_matrix maps Earth target to South Pole. 
                # p3d_unit is currently in the layout coordinate system (where target is at South Pole).
                # We need to find the Earth coordinate. v_earth = R_inv @ v_layout = rot_matrix.T @ v_layout
                tex_rot_matrix = get_rotation_matrix_to_pole(options['rotate_pole_lat'], options['rotate_pole_lon'])
                # p3d_unit is Nx3. v @ M applies M.T. We want rot_matrix.T, so we do p3d_unit @ tex_rot_matrix
                p3d_unit = p3d_unit @ tex_rot_matrix

            lat = np.degrees(np.arcsin(np.clip(p3d_unit[:, 2], -1.0, 1.0)))
            lon = np.degrees(np.arctan2(p3d_unit[:, 1], p3d_unit[:, 0]))
            
            if projection_type == 'mercator':
                lat_rad = np.radians(lat)
                psi = np.log(np.abs(np.tan(np.pi/4.0 + lat_rad/2.0)))
                psi_max = np.pi * ysize / xsize
                j_coords = (1.0 - psi / psi_max) * (ysize / 2.0)
            else:
                # 標準正距円筒図法: 北が上(j=0), 南が下(j=ysize)
                j_coords = (90.0 - lat) * (ysize / 180.0)
            
            i_coords = np.mod((lon + 180.0) * (xsize / 360.0), xsize)
            
            j_indices = np.clip(j_coords.astype(int), 0, ysize - 1)
            i_indices = np.clip(i_coords.astype(int), 0, xsize - 1)
            
            colors = input_array[j_indices, i_indices]
            if colors.shape[1] == 3:
                output_image[mask, :3] = colors
                output_image[mask, 3] = 255
            else:
                output_image[mask] = colors

        print("\n計算完了。境界線を描画しています...", flush=True)
        
        final_im = Image.fromarray(output_image)
        draw = ImageDraw.Draw(final_im)
        
        # Step 3: Draw borders on top of projected faces
        if draw_border and development_data:
            for occurrences in edge_groups_3d.values():
                for occ in occurrences:
                    if edge_counts_2d[occ['key_2d']] == 1:
                        p1_pix = plane_to_pixel(occ['v1_2d'])
                        p2_pix = plane_to_pixel(occ['v2_2d'])
                        draw.line([p1_pix, p2_pix], fill=border_color, width=border_width)

        # Save output
        if final_im.mode == 'RGBA':
            final_im = final_im.convert('RGB')
        final_im.save(output_path)
        
        return np.array(final_im)
