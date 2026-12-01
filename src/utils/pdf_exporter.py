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
