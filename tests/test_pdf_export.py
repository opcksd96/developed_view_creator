"""A4横PDFエクスポーターおよびサーバーダウンロードAPIのテスト。

実行方法: プロジェクトルートで `python tests/test_pdf_export.py`
"""
import asyncio
import io
import os
import re
import sys
import tempfile
import unittest
import uuid
import zlib

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PIL import Image, PdfParser

from src.projection.sheet_decorator import decorate_unfolded_sheet
from src.utils.pdf_exporter import (
    A4_LANDSCAPE_HEIGHT_MM,
    A4_LANDSCAPE_WIDTH_MM,
    A4_MARGIN_X_MM,
    A4_MARGIN_Y_MM,
    A4_PRINTABLE_HEIGHT_MM,
    A4_PRINTABLE_WIDTH_MM,
    MM_TO_PT,
    build_a4_landscape_pdf_bytes,
    compute_a4_landscape_placement_pt,
    save_image_high_quality,
)


def _verify_pdf_structure(tc: unittest.TestCase, pdf_bytes: bytes, expected_w: int, expected_h: int) -> bytes:
    tc.assertTrue(pdf_bytes.startswith(b"%PDF-1.4\n"))
    tc.assertTrue(pdf_bytes.rstrip().endswith(b"%%EOF"))

    # Verify startxref & xref table byte offsets strictly match every object
    startxref_match = re.search(rb"startxref\n(\d+)\n%%EOF", pdf_bytes)
    tc.assertIsNotNone(startxref_match)
    xref_pos = int(startxref_match.group(1))
    tc.assertEqual(pdf_bytes[xref_pos : xref_pos + 5], b"xref\n")

    xref_section = pdf_bytes[xref_pos : startxref_match.start()].decode("ascii")
    entries = re.findall(r"^(\d{10}) (\d{5}) ([nf]) $", xref_section, flags=re.MULTILINE)
    tc.assertEqual(len(entries), 7)  # obj 0 .. 6
    tc.assertEqual(entries[0], ("0000000000", "65535", "f"))

    for obj_id, (offset_s, gen_s, flag) in enumerate(entries[1:], start=1):
        tc.assertEqual(gen_s, "00000")
        tc.assertEqual(flag, "n")
        off = int(offset_s)
        expected_header = f"{obj_id} 0 obj\n".encode("ascii")
        tc.assertEqual(pdf_bytes[off : off + len(expected_header)], expected_header)

    # Verify MediaBox matches ISO A4 Landscape (297 x 210 mm)
    mb_match = re.search(rb"/MediaBox \[0 0 ([0-9.]+) ([0-9.]+)\]", pdf_bytes)
    tc.assertIsNotNone(mb_match)
    tc.assertAlmostEqual(float(mb_match.group(1)), A4_LANDSCAPE_WIDTH_MM * MM_TO_PT, places=3)
    tc.assertAlmostEqual(float(mb_match.group(2)), A4_LANDSCAPE_HEIGHT_MM * MM_TO_PT, places=3)

    # Verify FlateDecode RGB XObject decompresses cleanly to expected pixel byte count
    img_match = re.search(
        rb"/Width (\d+) /Height (\d+) /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /FlateDecode /Length (\d+) >>\nstream\n",
        pdf_bytes,
    )
    tc.assertIsNotNone(img_match)
    w = int(img_match.group(1))
    h = int(img_match.group(2))
    stream_len = int(img_match.group(3))
    tc.assertEqual((w, h), (expected_w, expected_h))

    stream_start = img_match.end()
    compressed = pdf_bytes[stream_start : stream_start + stream_len]
    raw_rgb = zlib.decompress(compressed)
    tc.assertEqual(len(raw_rgb), expected_w * expected_h * 3)

    # Verify Pillow's PdfParser can parse the PDF without errors
    parser = PdfParser.PdfParser(buf=bytearray(pdf_bytes))
    tc.assertIsNotNone(parser.pages_ref)
    return raw_rgb


class TestPdfExport(unittest.TestCase):
    def test_a4_landscape_placement_wide_and_tall(self):
        # Wide image: width-constrained to 287.0 mm (5 mm L/R margin)
        wide = compute_a4_landscape_placement_pt(2000, 1000)
        self.assertAlmostEqual(wide["draw_w_mm"], A4_PRINTABLE_WIDTH_MM, places=6)
        self.assertAlmostEqual(wide["draw_h_mm"], A4_PRINTABLE_WIDTH_MM / 2.0, places=6)
        self.assertAlmostEqual(wide["x_mm"], A4_MARGIN_X_MM, places=6)
        self.assertAlmostEqual(
            wide["y_mm"],
            (A4_LANDSCAPE_HEIGHT_MM - A4_PRINTABLE_WIDTH_MM / 2.0) / 2.0,
            places=6,
        )

        # Square image: height-constrained to 200.0 mm (5 mm T/B margin)
        square = compute_a4_landscape_placement_pt(1000, 1000)
        self.assertAlmostEqual(square["draw_h_mm"], A4_PRINTABLE_HEIGHT_MM, places=6)
        self.assertAlmostEqual(square["draw_w_mm"], A4_PRINTABLE_HEIGHT_MM, places=6)
        self.assertAlmostEqual(square["y_mm"], A4_MARGIN_Y_MM, places=6)
        self.assertAlmostEqual(
            square["x_mm"],
            (A4_LANDSCAPE_WIDTH_MM - A4_PRINTABLE_HEIGHT_MM) / 2.0,
            places=6,
        )

    def test_decorated_sheet_fills_a4_landscape_with_minimal_margins(self):
        core = Image.new("RGB", (2600, 1750), (255, 255, 255))
        decorated = decorate_unfolded_sheet(
            core,
            {
                "mode": "stars",
                "shape": "truncated_icosahedron",
                "method": "canonical",
                "px_per_unit": 400.0,
            },
        )
        layout = compute_a4_landscape_placement_pt(decorated.width, decorated.height)
        # Sheet frame should fill the A4 printable area with ~5mm margin on all 4 sides
        self.assertAlmostEqual(layout["x_mm"], A4_MARGIN_X_MM, places=1)
        self.assertAlmostEqual(layout["y_mm"], A4_MARGIN_Y_MM, places=1)
        self.assertAlmostEqual(layout["draw_w_mm"], A4_PRINTABLE_WIDTH_MM, places=1)
        self.assertAlmostEqual(layout["draw_h_mm"], A4_PRINTABLE_HEIGHT_MM, places=1)

    def test_preview_star_dots_compact(self):
        import numpy as np
        from src.utils.star_mapper import generate_vector_star_preview

        # Single bright 0-mag star at center (RA=180, Dec=0) -> pixel (500, 250)
        stars = [{"id": 1, "ra": 180.0, "dec": 0.0, "mag": 0.0}]
        im = generate_vector_star_preview(stars, [], {"mag_limit": 4.0}, width=1000, height=500)
        arr = np.array(im)
        dark_pixels = int(np.sum(arr[:, :, 0] < 128))
        # Radius ~3.2px -> area ~32-55 px (previously radius 8px -> ~200+ px)
        self.assertGreater(dark_pixels, 15)
        self.assertLess(dark_pixels, 65)

    def test_pipeline_progress_callback(self):
        from src.pipeline_runner import PipelineRunner

        events = []

        def on_progress(pct, msg):
            events.append((pct, msg))

        with tempfile.TemporaryDirectory() as tmp:
            out_path = os.path.join(tmp, "prog.png")
            PipelineRunner().run(
                {
                    "shape": "tetrahedron",
                    "method": "canonical",
                    "scale": 600,
                    "speedup": 0,
                    "output": out_path,
                    "star_chart": True,
                    "quality": "preview",
                    "mag_limit": 2.5,
                    "decorate_sheet": True,
                    "progress_callback": on_progress,
                }
            )
            self.assertGreaterEqual(len(events), 5)
            pcts = [p for p, _ in events]
            self.assertEqual(pcts, sorted(pcts))
            self.assertEqual(pcts[-1], 100)

    def test_build_a4_landscape_pdf_lossless_and_unicode_title(self):
        im = Image.new("RGB", (320, 200), (240, 245, 250))
        im.putpixel((10, 20), (255, 0, 128))

        pdf_bytes = build_a4_landscape_pdf_bytes(im, title="世界地図展開図 (テスト)")
        raw_rgb = _verify_pdf_structure(self, pdf_bytes, 320, 200)
        self.assertEqual(raw_rgb, im.tobytes("raw", "RGB"))
        self.assertIn(b"<FEFF", pdf_bytes)

    def test_build_a4_landscape_pdf_rgba_composited_on_white(self):
        im = Image.new("RGBA", (64, 48), (0, 0, 0, 0))
        pdf_bytes = build_a4_landscape_pdf_bytes(im)
        raw_rgb = _verify_pdf_structure(self, pdf_bytes, 64, 48)
        self.assertEqual(raw_rgb[:3], b"\xff\xff\xff")

    def test_save_image_high_quality_and_sheet_decorator(self):
        with tempfile.TemporaryDirectory() as tmp:
            core = Image.new("RGB", (800, 500), (220, 230, 240))
            decorated = decorate_unfolded_sheet(
                core,
                {
                    "mode": "globe",
                    "shape": "cube",
                    "method": "canonical",
                    "px_per_unit": 200.0,
                },
            )
            jpg_path = os.path.join(tmp, "out.jpg")
            png_path = os.path.join(tmp, "out.png")
            pdf_path = os.path.join(tmp, "out.pdf")

            save_image_high_quality(decorated, jpg_path)
            save_image_high_quality(decorated, png_path)
            save_image_high_quality(decorated, pdf_path)

            self.assertGreater(os.path.getsize(jpg_path), 0)
            self.assertGreater(os.path.getsize(png_path), 0)
            with open(pdf_path, "rb") as f:
                _verify_pdf_structure(self, f.read(), decorated.width, decorated.height)

    def test_server_download_endpoints(self):
        import webapp.server as server

        with tempfile.TemporaryDirectory() as tmp:
            job_id = str(uuid.uuid4())
            master_path = os.path.join(tmp, f"{job_id}.png")
            im = Image.new("RGB", (400, 240), (20, 40, 80))
            im.save(master_path, format="PNG")

            server.JOBS[job_id] = {
                "status": "success",
                "job_id": job_id,
                "image_url": f"/outputs/{job_id}.png",
                "jpg_url": f"/api/jobs/{job_id}/download?format=jpg",
                "pdf_url": f"/api/jobs/{job_id}/download?format=pdf",
                "output_path": master_path,
                "meta": {
                    "shape": "cube",
                    "input_type": "globe",
                    "sheet_title": "テスト地球儀",
                    "preset": "",
                },
                "finished_at": 0.0,
            }

            try:
                # 1. Status endpoint should not leak local output_path
                st_json = asyncio.run(server.get_job_status(job_id))
                self.assertEqual(st_json["job_id"], job_id)
                self.assertNotIn("output_path", st_json)
                self.assertEqual(st_json["pdf_url"], f"/api/jobs/{job_id}/download?format=pdf")

                # 2. On-demand PDF export
                r_pdf = server.download_job_output(job_id=job_id, format="pdf")
                self.assertEqual(r_pdf.status_code, 200)
                self.assertEqual(r_pdf.media_type, "application/pdf")
                self.assertIn('filename="historica_cube.pdf"', r_pdf.headers["content-disposition"])
                raw_rgb = _verify_pdf_structure(self, r_pdf.body, 400, 240)
                self.assertEqual(raw_rgb, im.tobytes("raw", "RGB"))

                # 3. High-quality JPG export
                r_jpg = server.download_job_output(job_id=job_id, format="jpg")
                self.assertEqual(r_jpg.status_code, 200)
                self.assertEqual(r_jpg.media_type, "image/jpeg")
                self.assertIn('filename="historica_cube.jpg"', r_jpg.headers["content-disposition"])
                with Image.open(io.BytesIO(r_jpg.body)) as decoded_jpg:
                    self.assertEqual(decoded_jpg.format, "JPEG")
                    self.assertEqual(decoded_jpg.size, (400, 240))

                # 4. PNG export
                r_png = server.download_job_output(job_id=job_id, format="png")
                self.assertEqual(r_png.status_code, 200)
                self.assertEqual(r_png.media_type, "image/png")

                # 5. Path traversal / invalid job id rejected
                r_bad = server.download_job_output(job_id="../../etc/passwd", format="pdf")
                self.assertEqual(r_bad.status_code, 404)

                # 6. If httpx is available, also verify through full ASGI TestClient
                try:
                    import httpx  # noqa: F401
                    from fastapi.testclient import TestClient

                    client = TestClient(server.app)
                    res_pdf = client.get(f"/api/jobs/{job_id}/download?format=pdf")
                    self.assertEqual(res_pdf.status_code, 200)
                    self.assertEqual(res_pdf.headers["content-type"], "application/pdf")
                    _verify_pdf_structure(self, res_pdf.content, 400, 240)

                    res_bad_fmt = client.get(f"/api/jobs/{job_id}/download?format=exe")
                    self.assertEqual(res_bad_fmt.status_code, 422)
                except ImportError:
                    pass
            finally:
                server.JOBS.pop(job_id, None)


if __name__ == "__main__":
    unittest.main(verbosity=2)
