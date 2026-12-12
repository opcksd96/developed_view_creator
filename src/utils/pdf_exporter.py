"""
A4横（ランドスケープ）印刷対応の高画質PDFエクスポーター。

シート装飾モジュール (`sheet_decorator.py`) の「A4横印刷目安（有効領域 287×200mm）」と
完全に一致する用紙・余白仕様（297×210mm, 上下左右余白 5mm）で、
生成済み展開図画像をリサンプリング劣化なし・可逆圧縮（FlateDecode）のまま
1ページPDFとして出力します。
"""
from __future__ import annotations

import datetime
import io
import os
import zlib
from typing import Union

from PIL import Image

# ISO 216 A4 Landscape (mm)
A4_LANDSCAPE_WIDTH_MM: float = 297.0
A4_LANDSCAPE_HEIGHT_MM: float = 210.0

# 印刷余白 (mm)
# 上下左右 5.0mm -> 有効領域 287.0mm x 200.0mm (一般プリンタの非印刷領域を回避しつつ最大限に活用)
A4_MARGIN_X_MM: float = 5.0
A4_MARGIN_Y_MM: float = 5.0
A4_PRINTABLE_WIDTH_MM: float = A4_LANDSCAPE_WIDTH_MM - 2.0 * A4_MARGIN_X_MM
A4_PRINTABLE_HEIGHT_MM: float = A4_LANDSCAPE_HEIGHT_MM - 2.0 * A4_MARGIN_Y_MM

MM_TO_PT: float = 72.0 / 25.4


def compute_a4_landscape_scale_mm_per_px(img_width: int, img_height: int) -> float:
    """
    画像サイズ (px) を A4横印刷有効領域 (265mm x 186mm) にアスペクト比維持で
    収めたときの物理スケール (mm/px) を返す。
    """
    if img_width <= 0 or img_height <= 0:
        raise ValueError(f"Invalid image dimensions: {img_width}x{img_height}")
    return min(
        A4_PRINTABLE_WIDTH_MM / float(img_width),
        A4_PRINTABLE_HEIGHT_MM / float(img_height),
    )


def compute_a4_landscape_placement_pt(img_width: int, img_height: int) -> dict[str, float]:
    """
    A4横ページ (pt) 上での画像配置矩形 (x, y, width, height) と
    ページ寸法・実効DPIを算出する。
    """
    scale_mm_per_px = compute_a4_landscape_scale_mm_per_px(img_width, img_height)
    draw_w_mm = img_width * scale_mm_per_px
    draw_h_mm = img_height * scale_mm_per_px
    x_mm = (A4_LANDSCAPE_WIDTH_MM - draw_w_mm) / 2.0
    y_mm = (A4_LANDSCAPE_HEIGHT_MM - draw_h_mm) / 2.0

    effective_dpi = 25.4 / scale_mm_per_px
    return {
        "page_w_pt": A4_LANDSCAPE_WIDTH_MM * MM_TO_PT,
        "page_h_pt": A4_LANDSCAPE_HEIGHT_MM * MM_TO_PT,
        "x_pt": x_mm * MM_TO_PT,
        "y_pt": y_mm * MM_TO_PT,
        "w_pt": draw_w_mm * MM_TO_PT,
        "h_pt": draw_h_mm * MM_TO_PT,
        "draw_w_mm": draw_w_mm,
        "draw_h_mm": draw_h_mm,
        "x_mm": x_mm,
        "y_mm": y_mm,
        "scale_mm_per_px": scale_mm_per_px,
        "effective_dpi": effective_dpi,
    }


def _encode_pdf_text(text: str) -> bytes:
    """日本語を含む文字列を PDF 仕様準拠の UTF-16BE Hex 文字列へ変換する。"""
    encoded = b"\xfe\xff" + text.encode("utf-16-be")
    return b"<" + encoded.hex().upper().encode("ascii") + b">"


def _prepare_rgb_image(source: Union[Image.Image, str, os.PathLike]) -> Image.Image:
    """入力画像またはパスを白背景合成済みの RGB Image として返す。"""
    if isinstance(source, Image.Image):
        im = source
    else:
        im = Image.open(source)

    if im.mode == "RGB":
        return im
    if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
        rgba = im.convert("RGBA")
        bg = Image.new("RGB", rgba.size, (255, 255, 255))
        bg.paste(rgba, mask=rgba.split()[3])
        return bg
    return im.convert("RGB")


def build_a4_landscape_pdf_bytes(
    source: Union[Image.Image, str, os.PathLike],
    title: str = "HISTORICA - The Map Unfolder",
) -> bytes:
    """
    指定画像（PIL.Image またはファイルパス）を A4横1ページに中央配置した
    PDF 1.4 バイナリを生成して返す。

    画像データは再サンプリングを行わず、元のピクセル解像度のまま
    FlateDecode（可逆圧縮）XObject として埋め込む。
    """
    im = _prepare_rgb_image(source)
    width, height = im.size
    layout = compute_a4_landscape_placement_pt(width, height)

    raw_rgb = im.tobytes("raw", "RGB")
    compressed_img = zlib.compress(raw_rgb, level=6)

    content_stream = (
        f"q\n"
        f"{layout['w_pt']:.4f} 0 0 {layout['h_pt']:.4f} "
        f"{layout['x_pt']:.4f} {layout['y_pt']:.4f} cm\n"
        f"/Im0 Do\n"
        f"Q\n"
    ).encode("ascii")

    now_utc = datetime.datetime.now(datetime.timezone.utc).strftime("D:%Y%m%d%H%M%S+00'00'")
    safe_title = (title or "HISTORICA - The Map Unfolder").strip()

    objects: list[bytes] = [
        # 1: Catalog
        b"<< /Type /Catalog /Pages 2 0 R >>",
        # 2: Pages
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        # 3: Page (A4 Landscape)
        (
            f"<< /Type /Page /Parent 2 0 R "
            f"/MediaBox [0 0 {layout['page_w_pt']:.4f} {layout['page_h_pt']:.4f}] "
            f"/Resources << /XObject << /Im0 4 0 R >> /ProcSet [/PDF /ImageC] >> "
            f"/Contents 5 0 R >>"
        ).encode("ascii"),
        # 4: Image XObject (Lossless FlateDecode RGB)
        (
            f"<< /Type /XObject /Subtype /Image "
            f"/Width {width} /Height {height} "
            f"/ColorSpace /DeviceRGB /BitsPerComponent 8 "
            f"/Filter /FlateDecode /Length {len(compressed_img)} >>\n"
            f"stream\n"
        ).encode("ascii")
        + compressed_img
        + b"\nendstream",
        # 5: Page Content Stream
        (
            f"<< /Length {len(content_stream)} >>\nstream\n".encode("ascii")
            + content_stream
            + b"endstream"
        ),
        # 6: Document Info
        (
            b"<< /Title "
            + _encode_pdf_text(safe_title)
            + b" /Creator "
            + _encode_pdf_text("HISTORICA - The Map Unfolder")
            + b" /Producer "
            + _encode_pdf_text("HISTORICA A4 Landscape PDF Exporter")
            + f" /CreationDate ({now_utc}) /ModDate ({now_utc}) >>".encode("ascii")
        ),
    ]

    buf = io.BytesIO()
    # PDF 1.4 ヘッダ + バイナリ識別コメント (ISO 32000-1)
    buf.write(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")

    offsets: list[int] = [0]
    for obj_id, body in enumerate(objects, start=1):
        offsets.append(buf.tell())
        buf.write(f"{obj_id} 0 obj\n".encode("ascii"))
        buf.write(body)
        buf.write(b"\nendobj\n")

    xref_offset = buf.tell()
    num_entries = len(objects) + 1
    buf.write(f"xref\n0 {num_entries}\n".encode("ascii"))
    buf.write(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        buf.write(f"{off:010d} 00000 n \n".encode("ascii"))

    buf.write(
        (
            f"trailer\n<< /Size {num_entries} /Root 1 0 R /Info 6 0 R >>\n"
            f"startxref\n{xref_offset}\n%%EOF\n"
        ).encode("ascii")
    )
    return buf.getvalue()


def build_tiled_pdf_bytes(
    source: Union[Image.Image, str, os.PathLike],
    title: str = "HISTORICA - The Map Unfolder",
    cols: int = 2,
    rows: int = 1,
    overlap_mm: float = 10.0,
) -> bytes:
    """
    展開図画像を cols×rows に等分し、各タイルを A4 1ページに割り付けた
    複数ページ PDF を返す（貼り合わせて大きな地球儀を作るための分割印刷）。

    - 全タイル共通の印刷スケール (mm/px) を使い、タイルが A4 有効領域に
      収まる最大倍率で印刷する。用紙の向きはタイルのアスペクトで自動選択。
    - タイル境界には overlap_mm 分の重なりを持たせ、切り取り線（破線）と
      位置合わせマーク（十字）、ページ番号を描画する。
    """
    im = _prepare_rgb_image(source)
    width, height = im.size
    cols = max(1, min(4, int(cols)))
    rows = max(1, min(4, int(rows)))
    if cols == 1 and rows == 1:
        return build_a4_landscape_pdf_bytes(im, title=title)

    cell_w = width / cols
    cell_h = height / rows

    def fit_scale(ov_px: float) -> tuple[float, bool]:
        tw = cell_w + ov_px
        th = cell_h + ov_px
        land = min(A4_PRINTABLE_WIDTH_MM / tw, A4_PRINTABLE_HEIGHT_MM / th)
        port = min(A4_PRINTABLE_HEIGHT_MM / tw, A4_PRINTABLE_WIDTH_MM / th)
        return (land, True) if land >= port else (port, False)

    # 重なり量 (px) は印刷スケール依存のため2パスで確定する
    s_est, _ = fit_scale(0.0)
    ov_px = overlap_mm / s_est if s_est > 0 else 0.0
    scale, landscape = fit_scale(ov_px)
    ov_px = overlap_mm / scale if scale > 0 else 0.0
    half_ov = ov_px / 2.0

    page_w_mm = A4_LANDSCAPE_WIDTH_MM if landscape else A4_LANDSCAPE_HEIGHT_MM
    page_h_mm = A4_LANDSCAPE_HEIGHT_MM if landscape else A4_LANDSCAPE_WIDTH_MM
    total_pages = cols * rows

    # オブジェクト番号: 1 Catalog, 2 Pages, 3 Font, 以降ページごとに Page/Image/Content
    font_id = 3
    page_ids = [4 + 3 * k for k in range(total_pages)]
    info_id = 4 + 3 * total_pages

    objects: dict[int, bytes] = {}
    objects[1] = b"<< /Type /Catalog /Pages 2 0 R >>"
    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
    objects[2] = f"<< /Type /Pages /Kids [{kids}] /Count {total_pages} >>".encode("ascii")
    objects[font_id] = b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"

    page_no = 0
    for j in range(rows):
        for i in range(cols):
            page_no += 1
            x0 = max(0.0, i * cell_w - (half_ov if i > 0 else 0.0))
            x1 = min(float(width), (i + 1) * cell_w + (half_ov if i < cols - 1 else 0.0))
            y0 = max(0.0, j * cell_h - (half_ov if j > 0 else 0.0))
            y1 = min(float(height), (j + 1) * cell_h + (half_ov if j < rows - 1 else 0.0))
            tile = im.crop((int(round(x0)), int(round(y0)), int(round(x1)), int(round(y1))))
            tw_px, th_px = tile.size
            tile_w_mm = (x1 - x0) * scale
            tile_h_mm = (y1 - y0) * scale
            px_mm = (page_w_mm - tile_w_mm) / 2.0
            py_mm = (page_h_mm - tile_h_mm) / 2.0

            def to_page(mx: float, my: float) -> tuple[float, float]:
                # マスター画像座標 (px, 左上原点) -> ページ座標 (pt, 左下原点)
                return (
                    (px_mm + (mx - x0) * scale) * MM_TO_PT,
                    (py_mm + (y1 - my) * scale) * MM_TO_PT,
                )

            lines = [
                "q",
                f"{tile_w_mm * MM_TO_PT:.4f} 0 0 {tile_h_mm * MM_TO_PT:.4f} "
                f"{px_mm * MM_TO_PT:.4f} {py_mm * MM_TO_PT:.4f} cm",
                "/Im0 Do",
                "Q",
                "0.6 g",
                "0.5 w",
            ]
            # 切り取り線（内側のセル境界、破線）
            lines.append("[3 3] 0 d")
            if i > 0:
                xa, ya = to_page(i * cell_w, y0)
                xb, yb = to_page(i * cell_w, y1)
                lines.append(f"{xa:.2f} {ya:.2f} m {xb:.2f} {yb:.2f} l S")
            if i < cols - 1:
                xa, ya = to_page((i + 1) * cell_w, y0)
                xb, yb = to_page((i + 1) * cell_w, y1)
                lines.append(f"{xa:.2f} {ya:.2f} m {xb:.2f} {yb:.2f} l S")
            if j > 0:
                xa, ya = to_page(x0, j * cell_h)
                xb, yb = to_page(x1, j * cell_h)
                lines.append(f"{xa:.2f} {ya:.2f} m {xb:.2f} {yb:.2f} l S")
            if j < rows - 1:
                xa, ya = to_page(x0, (j + 1) * cell_h)
                xb, yb = to_page(x1, (j + 1) * cell_h)
                lines.append(f"{xa:.2f} {ya:.2f} m {xb:.2f} {yb:.2f} l S")
            # 位置合わせマーク（セル四隅の十字）
            lines.append("[] 0 d")
            arm = 4.0 * MM_TO_PT
            for cx in (i * cell_w, (i + 1) * cell_w):
                for cy in (j * cell_h, (j + 1) * cell_h):
                    px_, py_ = to_page(cx, cy)
                    lines.append(f"{px_ - arm:.2f} {py_:.2f} m {px_ + arm:.2f} {py_:.2f} l S")
                    lines.append(f"{px_:.2f} {py_ - arm:.2f} m {px_:.2f} {py_ + arm:.2f} l S")
            # ページ番号ラベル
            label = f"HISTORICA  col {i + 1}/{cols}  row {j + 1}/{rows}  page {page_no}/{total_pages}"
            lines += [
                "BT",
                f"/F1 8 Tf",
                "0.4 g",
                f"{5.0 * MM_TO_PT:.2f} {(page_h_mm - 4.0) * MM_TO_PT:.2f} Td",
                f"({label}) Tj",
                "ET",
            ]
            content_stream = ("\n".join(lines) + "\n").encode("ascii")

            compressed_img = zlib.compress(tile.tobytes("raw", "RGB"), level=6)
            page_id = page_ids[page_no - 1]
            objects[page_id] = (
                f"<< /Type /Page /Parent 2 0 R "
                f"/MediaBox [0 0 {page_w_mm * MM_TO_PT:.4f} {page_h_mm * MM_TO_PT:.4f}] "
                f"/Resources << /XObject << /Im0 {page_id + 1} 0 R >> "
                f"/Font << /F1 {font_id} 0 R >> /ProcSet [/PDF /Text /ImageC] >> "
                f"/Contents {page_id + 2} 0 R >>"
            ).encode("ascii")
            objects[page_id + 1] = (
                f"<< /Type /XObject /Subtype /Image "
                f"/Width {tw_px} /Height {th_px} "
                f"/ColorSpace /DeviceRGB /BitsPerComponent 8 "
                f"/Filter /FlateDecode /Length {len(compressed_img)} >>\n"
                f"stream\n"
            ).encode("ascii") + compressed_img + b"\nendstream"
            objects[page_id + 2] = (
                f"<< /Length {len(content_stream)} >>\nstream\n".encode("ascii")
                + content_stream
                + b"endstream"
            )

    now_utc = datetime.datetime.now(datetime.timezone.utc).strftime("D:%Y%m%d%H%M%S+00'00'")
    safe_title = (title or "HISTORICA - The Map Unfolder").strip()
    objects[info_id] = (
        b"<< /Title "
        + _encode_pdf_text(safe_title)
        + b" /Creator "
        + _encode_pdf_text("HISTORICA - The Map Unfolder")
        + b" /Producer "
        + _encode_pdf_text("HISTORICA Tiled PDF Exporter")
        + f" /CreationDate ({now_utc}) /ModDate ({now_utc}) >>".encode("ascii")
    )

    buf = io.BytesIO()
    buf.write(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets: dict[int, int] = {}
    for obj_id in sorted(objects):
        offsets[obj_id] = buf.tell()
        buf.write(f"{obj_id} 0 obj\n".encode("ascii"))
        buf.write(objects[obj_id])
        buf.write(b"\nendobj\n")

    xref_offset = buf.tell()
    num_entries = info_id + 1
    buf.write(f"xref\n0 {num_entries}\n".encode("ascii"))
    buf.write(b"0000000000 65535 f \n")
    for obj_id in range(1, num_entries):
        buf.write(f"{offsets[obj_id]:010d} 00000 n \n".encode("ascii"))
    buf.write(
        (
            f"trailer\n<< /Size {num_entries} /Root 1 0 R /Info {info_id} 0 R >>\n"
            f"startxref\n{xref_offset}\n%%EOF\n"
        ).encode("ascii")
    )
    return buf.getvalue()


def build_sheet_pdf_bytes(
    sheets: list,
    title: str = "HISTORICA - The Map Unfolder",
    cols: int = 1,
    rows: int = 1,
) -> bytes:
    """
    面グループごとに分割レンダリングされたシート画像群を、A4複数ページPDFに
    割り付けて返す（面同士の接合部で分割する分割印刷用）。

    sheets: [{'path': 画像パス, 'col': int, 'row': int, 'px_per_unit': float}, ...]
    全シート共通の印刷スケール (mm/単位) を使い、最も大きいシートが A4 有効領域に
    収まる倍率で印刷する。用紙の向きはシートのアスペクトで自動選択。
    """
    prepared = []
    for sf in sheets:
        im = _prepare_rgb_image(sf["path"])
        px_per_unit = float(sf.get("px_per_unit") or 0.0)
        if px_per_unit <= 0:
            px_per_unit = float(im.size[0])
        prepared.append({
            "im": im,
            "col": int(sf.get("col", 0)),
            "row": int(sf.get("row", 0)),
            "unit_w": im.size[0] / px_per_unit,
            "unit_h": im.size[1] / px_per_unit,
        })
    if not prepared:
        raise ValueError("no sheets to export")
    prepared.sort(key=lambda s: (s["row"], s["col"]))

    # 全シート共通スケール (mm/単位): 各シートがA4有効領域に収まる最大値の最小
    mm_per_unit = None
    for s in prepared:
        landscape = s["unit_w"] >= s["unit_h"]
        s["landscape"] = landscape
        pw = A4_PRINTABLE_WIDTH_MM if landscape else A4_PRINTABLE_HEIGHT_MM
        ph = A4_PRINTABLE_HEIGHT_MM if landscape else A4_PRINTABLE_WIDTH_MM
        fit = min(pw / s["unit_w"], ph / s["unit_h"])
        mm_per_unit = fit if mm_per_unit is None else min(mm_per_unit, fit)

    total_pages = len(prepared)
    font_id = 3
    page_ids = [4 + 3 * k for k in range(total_pages)]
    info_id = 4 + 3 * total_pages

    objects: dict[int, bytes] = {}
    objects[1] = b"<< /Type /Catalog /Pages 2 0 R >>"
    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
    objects[2] = f"<< /Type /Pages /Kids [{kids}] /Count {total_pages} >>".encode("ascii")
    objects[font_id] = b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"

    for page_no, s in enumerate(prepared, start=1):
        im = s["im"]
        width, height = im.size
        page_w_mm = A4_LANDSCAPE_WIDTH_MM if s["landscape"] else A4_LANDSCAPE_HEIGHT_MM
        page_h_mm = A4_LANDSCAPE_HEIGHT_MM if s["landscape"] else A4_LANDSCAPE_WIDTH_MM
        draw_w_mm = s["unit_w"] * mm_per_unit
        draw_h_mm = s["unit_h"] * mm_per_unit
        x_mm = (page_w_mm - draw_w_mm) / 2.0
        y_mm = (page_h_mm - draw_h_mm) / 2.0

        label = (
            f"HISTORICA  col {s['col'] + 1}/{cols}  row {s['row'] + 1}/{rows}"
            f"  page {page_no}/{total_pages}"
        )
        content_stream = (
            "q\n"
            f"{draw_w_mm * MM_TO_PT:.4f} 0 0 {draw_h_mm * MM_TO_PT:.4f} "
            f"{x_mm * MM_TO_PT:.4f} {y_mm * MM_TO_PT:.4f} cm\n"
            "/Im0 Do\n"
            "Q\n"
            "BT\n"
            "/F1 8 Tf\n"
            "0.4 g\n"
            f"{5.0 * MM_TO_PT:.2f} {(page_h_mm - 4.0) * MM_TO_PT:.2f} Td\n"
            f"({label}) Tj\n"
            "ET\n"
        ).encode("ascii")

        compressed_img = zlib.compress(im.tobytes("raw", "RGB"), level=6)
        page_id = page_ids[page_no - 1]
        objects[page_id] = (
            f"<< /Type /Page /Parent 2 0 R "
            f"/MediaBox [0 0 {page_w_mm * MM_TO_PT:.4f} {page_h_mm * MM_TO_PT:.4f}] "
            f"/Resources << /XObject << /Im0 {page_id + 1} 0 R >> "
            f"/Font << /F1 {font_id} 0 R >> /ProcSet [/PDF /Text /ImageC] >> "
            f"/Contents {page_id + 2} 0 R >>"
        ).encode("ascii")
        objects[page_id + 1] = (
            f"<< /Type /XObject /Subtype /Image "
            f"/Width {width} /Height {height} "
            f"/ColorSpace /DeviceRGB /BitsPerComponent 8 "
            f"/Filter /FlateDecode /Length {len(compressed_img)} >>\n"
            f"stream\n"
        ).encode("ascii") + compressed_img + b"\nendstream"
        objects[page_id + 2] = (
            f"<< /Length {len(content_stream)} >>\nstream\n".encode("ascii")
            + content_stream
            + b"endstream"
        )

    now_utc = datetime.datetime.now(datetime.timezone.utc).strftime("D:%Y%m%d%H%M%S+00'00'")
    safe_title = (title or "HISTORICA - The Map Unfolder").strip()
    objects[info_id] = (
        b"<< /Title "
        + _encode_pdf_text(safe_title)
        + b" /Creator "
        + _encode_pdf_text("HISTORICA - The Map Unfolder")
        + b" /Producer "
        + _encode_pdf_text("HISTORICA Sheet PDF Exporter")
        + f" /CreationDate ({now_utc}) /ModDate ({now_utc}) >>".encode("ascii")
    )

    buf = io.BytesIO()
    buf.write(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets: dict[int, int] = {}
    for obj_id in sorted(objects):
        offsets[obj_id] = buf.tell()
        buf.write(f"{obj_id} 0 obj\n".encode("ascii"))
        buf.write(objects[obj_id])
        buf.write(b"\nendobj\n")

    xref_offset = buf.tell()
    num_entries = info_id + 1
    buf.write(f"xref\n0 {num_entries}\n".encode("ascii"))
    buf.write(b"0000000000 65535 f \n")
    for obj_id in range(1, num_entries):
        buf.write(f"{offsets[obj_id]:010d} 00000 n \n".encode("ascii"))
    buf.write(
        (
            f"trailer\n<< /Size {num_entries} /Root 1 0 R /Info {info_id} 0 R >>\n"
            f"startxref\n{xref_offset}\n%%EOF\n"
        ).encode("ascii")
    )
    return buf.getvalue()


def save_image_high_quality(im: Image.Image, output_path: str) -> None:
    """
    拡張子に応じた高画質設定で画像を保存する。
    JPEG保存時はデフォルト(quality=75, 4:2:0)による劣化を避け、
    quality=95 / subsampling=0 (4:4:4) で保存する。
    """
    ext = os.path.splitext(output_path)[1].lower()
    if ext in (".jpg", ".jpeg"):
        rgb = _prepare_rgb_image(im)
        rgb.save(output_path, format="JPEG", quality=95, subsampling=0, optimize=True)
    elif ext == ".pdf":
        pdf_bytes = build_a4_landscape_pdf_bytes(im)
        with open(output_path, "wb") as f:
            f.write(pdf_bytes)
    else:
        im.save(output_path)
