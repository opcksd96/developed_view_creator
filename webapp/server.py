import os
import sys

# プロジェクトルート（このファイルの親ディレクトリ）を sys.path に追加
# これにより、どのディレクトリからサーバーを起動しても src パッケージが解決される
_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

# カレントディレクトリもプロジェクトルートに固定（相対パス参照を安定化）
os.chdir(_project_root)

import io
import re
import uuid
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from fastapi import FastAPI, UploadFile, File, Form, Query, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse, FileResponse, Response
from pydantic import BaseModel
from typing import Optional
import numpy as np
from PIL import Image


from src.pipeline_runner import PipelineRunner
from src.image_processor.mollweide import convert_file_inplace as _convert_mollweide_inplace
from src.utils.pdf_exporter import (
    build_a4_landscape_pdf_bytes,
    build_sheet_pdf_bytes,
    build_tiled_pdf_bytes,
)
from src.utils.star_presets import list_presets_detailed

app = FastAPI(title="HISTORICA - The Map Unfolder")

# バックグラウンド投影ジョブ管理（長時間処理でのHTTPタイムアウト / Load failed 防止）
_executor = ThreadPoolExecutor(max_workers=2)
JOBS: dict[str, dict] = {}

# アップロード上限（公開デモ向け: 5MB）
MAX_UPLOAD_BYTES = 5 * 1024 * 1024

class UploadTooLargeError(ValueError):
    """アップロードがサイズ上限を超えたときに投げる。"""
    pass

def _save_upload_limited(file: UploadFile, dest: str) -> int:
    """アップロードを上限付きで保存する。超過したら書きかけファイルを消して例外を投げる。"""
    written = 0
    try:
        with open(dest, "wb") as buffer:
            while True:
                chunk = file.file.read(1024 * 1024)
                if not chunk:
                    break
                written += len(chunk)
                if written > MAX_UPLOAD_BYTES:
                    raise UploadTooLargeError(
                        "ファイルサイズが上限の5MBを超えています。5MB以下の画像を選んでください。"
                    )
                buffer.write(chunk)
    except UploadTooLargeError:
        if os.path.exists(dest):
            os.remove(dest)
        raise
    return written

# イースターエッグ: ファイル名にモルワイデ指定が含まれていたら、
# アップロード画像をモルワイデ図法→正距円筒図法に変換してから処理する（UIには出さない）
_MOLLWEIDE_TOKENS = ("mollweide", "molweide", "モルワイデ", "モルワイド")

def _maybe_convert_mollweide(path: str, filename: str) -> None:
    name = (filename or "").lower()
    if any(token in name for token in _MOLLWEIDE_TOKENS):
        print(f"--- Easter egg: Mollweide -> Equirectangular conversion for {filename} ---")
        _convert_mollweide_inplace(path)

# Ensure directories exist
os.makedirs("webapp/outputs", exist_ok=True)
os.makedirs("webapp/uploads", exist_ok=True)

# Mount static files
app.mount("/static", StaticFiles(directory="webapp/static"), name="static")
app.mount("/outputs", StaticFiles(directory="webapp/outputs"), name="outputs")

@app.on_event("startup")
async def startup_event():
    print("--- Server Starting: Pre-generating Star Maps ---")
    runner = PipelineRunner()
    
    # キャッシュを活用するため、起動時の削除処理をスキップします
                
    # This might take a few seconds, but ensures instant responses later
    runner.pregenerate_presets()
    print("--- Star Maps Pre-generated ---")

@app.get("/")
async def read_index():
    return FileResponse(
        "webapp/static/index.html",
        headers={"Cache-Control": "no-cache, no-store, must-revalidate"}
    )

@app.get("/favicon.ico", include_in_schema=False)
async def favicon():
    return FileResponse("webapp/static/favicon.ico", media_type="image/x-icon")

@app.get("/api/presets")
async def get_star_presets():
    return list_presets_detailed()

def _run_projection_job(job_id: str, params: dict, output_filename: str):
    """バックグラウンドスレッドで投影パイプラインを実行し、JOBS に進捗と結果を記録する"""
    print(f"--- Running Pipeline (job_id={job_id}) ---", flush=True)
    print(f"Shape: {params['shape']}, Method: {params['method']}, Star Chart: {params['star_chart']}, Preset: {params['preset']}", flush=True)

    def _on_progress(percent: int, message: str):
        job = JOBS.get(job_id)
        if job and job.get("status") == "running":
            job["progress"] = max(0, min(100, int(percent)))
            job["message"] = message

    try:
        run_params = dict(params)
        run_params["progress_callback"] = _on_progress
        runner = PipelineRunner()
        runner.run(run_params)
        print(f"Pipeline execution finished successfully (job_id={job_id}).", flush=True)
        JOBS[job_id] = {
            "status": "success",
            "job_id": job_id,
            "progress": 100,
            "message": "生成完了",
            "image_url": f"/outputs/{output_filename}",
            "jpg_url": f"/api/jobs/{job_id}/download?format=jpg",
            "pdf_url": f"/api/jobs/{job_id}/download?format=pdf",
            "output_path": params["output"],
            "meta": {
                "shape": params["shape"],
                "input_type": "stars" if params["star_chart"] else "globe",
                "sheet_title": params.get("sheet_title", ""),
                "preset": params.get("preset") or "",
                "split_cols": params.get("split_cols", 1),
                "split_rows": params.get("split_rows", 1),
                "sheet_files": run_params.get("_sheet_files") or [],
            },
            "finished_at": time.time(),
        }
    except Exception as e:
        import traceback
        traceback.print_exc()
        JOBS[job_id] = {
            "status": "error",
            "job_id": job_id,
            "message": str(e),
            "finished_at": time.time(),
        }
    # 古いジョブ履歴が増えすぎないよう直近100件に制限
    if len(JOBS) > 100:
        oldest_keys = sorted(JOBS.keys(), key=lambda k: JOBS[k].get("finished_at", float("inf")))[:len(JOBS) - 100]
        for k in oldest_keys:
            if JOBS[k].get("status") != "running":
                JOBS.pop(k, None)


_SAFE_JOB_ID_RE = re.compile(r"^[0-9a-fA-F-]+$")


def _resolve_job_image_path(job_id: str) -> Optional[str]:
    """job_id に対応するマスター出力画像パスを解決する（PNG優先、既存JPGにもフォールバック）。"""
    if not _SAFE_JOB_ID_RE.match(job_id):
        return None
    job = JOBS.get(job_id)
    if job and job.get("output_path") and os.path.exists(job["output_path"]):
        return job["output_path"]
    for ext in ("png", "jpg", "jpeg"):
        candidate = os.path.join("webapp", "outputs", f"{job_id}.{ext}")
        if os.path.exists(candidate):
            return candidate
    return None


@app.get("/api/jobs/{job_id}")
async def get_job_status(job_id: str):
    job = JOBS.get(job_id)
    if not job:
        return JSONResponse(status_code=404, content={"status": "error", "message": "Job not found"})
    return {k: v for k, v in job.items() if k != "output_path"}


@app.get("/api/jobs/{job_id}/download")
def download_job_output(
    job_id: str,
    format: str = Query("pdf", pattern="^(pdf|jpg|jpeg|png)$"),
):
    """
    デコード済みジョブのマスター画像から指定形式（PDF: A4横 / JPG: 高画質 / PNG: 可逆）を
    オンデマンド生成してダウンロード配信する。
    """
    master_path = _resolve_job_image_path(job_id)
    if not master_path:
        return JSONResponse(
            status_code=404,
            content={"status": "error", "message": "対象の出力画像が見つかりませんでした"},
        )

    fmt = "jpg" if format == "jpeg" else format
    job = JOBS.get(job_id) or {}
    meta = job.get("meta") or {}
    raw_shape = re.sub(r"[^a-zA-Z0-9_-]", "", str(meta.get("shape") or ""))
    file_stem = f"historica_{raw_shape}" if raw_shape else "historica_unfold"
    download_name = f"{file_stem}.{fmt}"
    headers = {
        "Content-Disposition": f'attachment; filename="{download_name}"',
        "Cache-Control": "no-store",
    }

    try:
        if fmt == "pdf":
            pdf_title = (meta.get("sheet_title") or "").strip() or (
                f"HISTORICA - {raw_shape}" if raw_shape else "HISTORICA - The Map Unfolder"
            )
            split_cols = max(1, min(4, int(meta.get("split_cols") or 1)))
            split_rows = max(1, min(4, int(meta.get("split_rows") or 1)))
            # 面グループ分割シートがあれば接合部で割った複数ページPDFを優先する
            sheet_files = meta.get("sheet_files") or []
            sheets = []
            base_dir = os.path.dirname(master_path)
            for sf in sheet_files:
                sheet_path = os.path.join(
                    base_dir, os.path.basename(str(sf.get("file") or "")))
                if os.path.exists(sheet_path):
                    sheets.append({
                        "path": sheet_path,
                        "col": sf.get("col", 0),
                        "row": sf.get("row", 0),
                        "px_per_unit": float(sf.get("px_per_unit") or 0),
                    })
            if sheets:
                pdf_bytes = build_sheet_pdf_bytes(
                    sheets, title=pdf_title, cols=split_cols, rows=split_rows)
            elif split_cols > 1 or split_rows > 1:
                pdf_bytes = build_tiled_pdf_bytes(
                    master_path, title=pdf_title, cols=split_cols, rows=split_rows)
            else:
                pdf_bytes = build_a4_landscape_pdf_bytes(master_path, title=pdf_title)
            return Response(content=pdf_bytes, media_type="application/pdf", headers=headers)

        if fmt == "jpg":
            with Image.open(master_path) as im:
                rgb = im.convert("RGB")
                buf = io.BytesIO()
                rgb.save(buf, format="JPEG", quality=95, subsampling=0, optimize=True)
            return Response(content=buf.getvalue(), media_type="image/jpeg", headers=headers)

        # png (lossless)
        with Image.open(master_path) as im:
            buf = io.BytesIO()
            im.save(buf, format="PNG")
        return Response(content=buf.getvalue(), media_type="image/png", headers=headers)
    except Exception as e:
        import traceback
        traceback.print_exc()
        return JSONResponse(
            status_code=500,
            content={"status": "error", "message": f"{fmt.upper()}の生成に失敗しました: {e}"},
        )


@app.post("/api/project")
def project(
    shape: str = Form(...),
    method: str = Form(...),
    scale: int = Form(...),
    speedup: int = Form(...),
    input_type: str = Form(...), # 'globe' or 'stars'
    preset: Optional[str] = Form(None),
    only_preset: bool = Form(False),
    mag_limit: float = Form(1.5),
    show_names: bool = Form(False),
    show_constellation_names: bool = Form(False),
    invert_star: bool = Form(False),
    add_grid: bool = Form(False),
    lat_interval: int = Form(10),
    lon_interval: int = Form(15),
    quality: str = Form("medium"),
    papercraft: Optional[bool] = Form(None),
    decorate_sheet: bool = Form(True),
    sheet_title: str = Form(""),
    split_cols: int = Form(1),
    split_rows: int = Form(1),
    offset_lon: float = Form(0.0),
    offset_lat: float = Form(0.0),
    flip_vertical: bool = Form(False),
    gore_segments: int = Form(12),
    draw_tabs: bool = Form(True),
    draw_border: bool = Form(True),
    file: Optional[UploadFile] = File(None)
):
    job_id = str(uuid.uuid4())
    # マスター出力は可逆PNGで保存し、表示・PDF変換・高画質JPG変換での劣化を防止
    output_filename = f"{job_id}.png"
    output_path = f"webapp/outputs/{output_filename}"
    
    last_upload_path = "webapp/uploads/last_upload.jpg"
    if input_type == 'globe' and file:
        upload_path = f"webapp/uploads/{job_id}_{file.filename}"
        try:
            _save_upload_limited(file, upload_path)
        except UploadTooLargeError as e:
            raise HTTPException(status_code=413, detail=str(e))
        _maybe_convert_mollweide(upload_path, file.filename)
        # キャッシュも更新
        with open(last_upload_path, "wb") as buffer:
            with open(upload_path, "rb") as src:
                shutil.copyfileobj(src, buffer)
        input_image_path = upload_path
    elif input_type == 'globe' and os.path.exists(last_upload_path):
        input_image_path = last_upload_path
    else:
        input_image_path = './input/publicdomainq-0021614hdq.jpg.pagespeed.ce.9U8YWjFlYY.jpg'

    # Resolution mapping
    res_map = {
        "preview": (500, 250),
        "low": (1000, 500),
        "medium": (2000, 1000),
        "high": (4000, 2000)
    }
    w, h = res_map.get(quality, (2000, 1000))

    params = {
        'shape': shape,
        'method': method,
        'scale': scale,
        'speedup': speedup,
        'output': output_path,
        'input': input_image_path,
        'star_chart': (input_type == 'stars'),
        'preset': preset,
        'only_preset': only_preset,
        'mag_limit': mag_limit,
        'show_names': show_names,
        'show_constellation_names': show_constellation_names,
        'invert_star': invert_star,
        'add_grid': add_grid,
        'papercraft': (method == 'canonical') if papercraft is None else papercraft,
        'decorate_sheet': decorate_sheet,
        'sheet_title': sheet_title,
        'split_cols': max(1, min(4, split_cols)),
        'split_rows': max(1, min(4, split_rows)),
        'lat_interval': lat_interval,
        'lon_interval': lon_interval,
        'quality': quality,
        'star_res_width': w,
        'star_res_height': h,
        'offset_lon': offset_lon,
        'offset_lat': offset_lat,
        'flip_vertical': flip_vertical,
        'gore_segments': max(3, min(72, gore_segments)),
        'no_tabs': not draw_tabs,
        'draw_border': draw_border,
        'stars_path': './data/stars/hip_main.dat',
        'const_path': './data/stars/constellationship.fab'
    }

    # 即座にジョブIDを返し、バックグラウンドスレッドで投影処理を実行
    JOBS[job_id] = {
        "status": "running",
        "job_id": job_id,
        "progress": 0,
        "message": "展開図を生成中...",
        "started_at": time.time(),
    }
    _executor.submit(_run_projection_job, job_id, params, output_filename)
    return {"status": "accepted", "job_id": job_id}

@app.post("/api/preview")
def get_preview(
    shape: str = Form(...),
    input_type: str = Form(...),
    preset: Optional[str] = Form(None),
    only_preset: bool = Form(False),
    mag_limit: float = Form(2.5),
    show_names: bool = Form(False),
    show_constellation_names: bool = Form(False),
    invert_star: bool = Form(False),
    add_grid: bool = Form(False),
    lat_interval: int = Form(10),
    lon_interval: int = Form(15),
    offset_lon: float = Form(0.0),
    offset_lat: float = Form(0.0),
    file: Optional[UploadFile] = File(None)
):
    try:
        job_id = f"preview_{uuid.uuid4()}"
        runner = PipelineRunner()
        w, h = 1000, 500

        # ════════════════════════════════════════════════
        # 共通のアップロード処理（キャッシュ化）
        last_upload_path = "webapp/uploads/last_upload.jpg"
        input_im = None
        if file:
            _save_upload_limited(file, last_upload_path)
            _maybe_convert_mollweide(last_upload_path, file.filename)
            input_im = Image.open(last_upload_path).convert('RGB')
        elif os.path.exists(last_upload_path) and input_type == 'globe':
            # ファイルが送られてこなかったが、過去のアップロードがある場合は再利用
            input_im = Image.open(last_upload_path).convert('RGB')

        # プレビューでは画像を回転させず、本番と同じ「生画像」を表示し、
        # 投影の中心（南極）となる位置に赤いマーカーを描画する
        params = {
            'star_chart': (input_type == 'stars'),
            'input_image_object': input_im,
            'input': last_upload_path if input_type == 'globe' and os.path.exists(last_upload_path) else None,
            'star_res_width': w,
            'star_res_height': h,
            'preset': preset,
            'only_preset': only_preset,
            'mag_limit': mag_limit,
            'show_names': show_names,
            'show_constellation_names': show_constellation_names,
            'invert_star': invert_star,
            'add_grid': add_grid,
            'lat_interval': lat_interval,
            'lon_interval': lon_interval,
        }
        
        base_im = runner.get_base_map_only(params, apply_rotation=False)
        
        if input_type == 'globe' and add_grid:
            print(f"--- Adding Grid to Globe Preview: Lat {lat_interval}, Lon {lon_interval} ---")
            from src.image_processor.image_preparator import prepare_image_processing
            class DummyGlobe: projection_data = {}; constants = {}
            prep_data = prepare_image_processing(
                DummyGlobe(), "", "", 0, 0,
                add_grid=True, lat_interval=lat_interval, lon_interval=lon_interval,
                input_image=base_im
            )
            base_im = prep_data['im']
            
        # ターゲット位置（offset_lat, offset_lon）にマーカーを描画
        from PIL import ImageDraw
        draw = ImageDraw.Draw(base_im)
        # 固定値 w, h ではなく、実際の画像サイズを使用する
        img_w, img_h = base_im.size
        target_x = (offset_lon + 180.0) / 360.0 * img_w
        target_y = (90.0 - offset_lat) / 180.0 * img_h
        
        r = 15
        draw.line((target_x - r, target_y, target_x + r, target_y), fill="red", width=3)
        draw.line((target_x, target_y - r, target_x, target_y + r), fill="red", width=3)
        draw.ellipse((target_x - r, target_y - r, target_x + r, target_y + r), outline="red", width=2)
        
        final_preview = base_im

        preview_filename = f"{job_id}.jpg"
        preview_path = f"webapp/outputs/{preview_filename}"
        final_preview.save(preview_path)
        return {"status": "success", "preview_url": f"/outputs/{preview_filename}"}
    except UploadTooLargeError as e:
        return JSONResponse(status_code=413, content={"status": "error", "message": str(e)})
    except Exception as e:
        import traceback
        traceback.print_exc()
        return JSONResponse(status_code=500, content={"status": "error", "message": str(e)})

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
