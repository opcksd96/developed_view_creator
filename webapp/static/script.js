let currentInputType = 'globe';
let presetMetaMap = {};
let currentJobId = null;
let currentDownloadUrls = {};

document.addEventListener('DOMContentLoaded', () => {
    fetchPresets();
    
    document.getElementById('run-btn').addEventListener('click', runProjection);
    document.getElementById('target-diameter').addEventListener('input', updateTargetSize);
    document.getElementById('gore-segments').addEventListener('change', onGoreSegmentsChange);
    document.getElementById('gore-segments-custom').addEventListener('input', updateTargetSize);
    updateTargetSize();
    document.getElementById('mag-limit').addEventListener('input', (e) => {
        document.getElementById('mag-value').innerText = `${e.target.value}`;
        debouncedUpdatePreview();
    });
    document.getElementById('add-grid').addEventListener('change', (e) => {
        document.getElementById('grid-intervals').classList.toggle('hidden', !e.target.checked);
        updatePreview();
    });
    document.getElementById('decorate-sheet').addEventListener('change', (e) => {
        const grp = document.getElementById('sheet-title-group');
        if (grp) grp.classList.toggle('hidden', !e.target.checked);
    });
    document.getElementById('preset-select').addEventListener('change', (e) => {
        applyPresetDefaults(e.target.value);
        updatePreview();
    });

    ['lat-interval', 'lon-interval'].forEach(id => {
        document.getElementById(id).addEventListener('input', debouncedUpdatePreview);
    });
    
    // Preview triggers
    ['show-names', 'show-constellation-names', 'only-preset', 'invert-star', 'offset-lon', 'offset-lat', 'lat-interval', 'lon-interval', 'shape-select', 'method-select'].forEach(id => {
        const el = document.getElementById(id);
        if (el) {
            el.addEventListener('change', updatePreview);
            el.addEventListener('input', debouncedUpdatePreview);
        }
    });

    document.getElementById('offset-lon').addEventListener('input', (e) => {
        document.getElementById('lon-offset-val').innerText = e.target.value;
        debouncedUpdatePreview();
    });
    document.getElementById('offset-lat').addEventListener('input', (e) => {
        document.getElementById('lat-offset-val').innerText = e.target.value;
        debouncedUpdatePreview();
    });
    
    // ファイルがロードされたらプレビューを更新
    document.getElementById('image-upload').addEventListener('change', () => {
        updatePreview();
    });

    // Initial preview
    updatePreview();
});

let previewTimeout = null;
function debouncedUpdatePreview() {
    if (previewTimeout) clearTimeout(previewTimeout);
    previewTimeout = setTimeout(updatePreview, 300);
}

// アップロード上限（サーバー側の制限と一致させる: 5MB）
const MAX_UPLOAD_BYTES = 5 * 1024 * 1024;
const UPLOAD_TOO_LARGE_MSG = 'ファイルサイズが上限の5MBを超えています。5MB以下の画像を選んでください。';

const imageUploadInput = document.getElementById('image-upload');
if (imageUploadInput) {
    imageUploadInput.addEventListener('change', () => {
        if (imageUploadInput.files.length > 0 && imageUploadInput.files[0].size > MAX_UPLOAD_BYTES) {
            alert(UPLOAD_TOO_LARGE_MSG);
        }
    });
}

async function updatePreview() {
    const previewImg = document.getElementById('base-map-preview');
    const loading = document.getElementById('base-map-loading');
    
    try {
        loading.classList.remove('hidden');
        const formData = new FormData();
        
        const getVal = (id) => document.getElementById(id).value;
        const getCheck = (id) => document.getElementById(id).checked;

        formData.append('shape', getVal('shape-select'));
        formData.append('input_type', currentInputType);
        formData.append('preset', getVal('preset-select'));
        formData.append('only_preset', getCheck('only-preset'));
        formData.append('mag_limit', getVal('mag-limit'));
        formData.append('show_names', getCheck('show-names'));
        formData.append('show_constellation_names', getCheck('show-constellation-names'));
        formData.append('invert_star', getCheck('invert-star'));
        formData.append('add_grid', getCheck('add-grid'));
        formData.append('lat_interval', getVal('lat-interval'));
        formData.append('lon_interval', getVal('lon-interval'));
        formData.append('offset_lon', getVal('offset-lon'));
        formData.append('offset_lat', getVal('offset-lat'));

        const fileInput = document.getElementById('image-upload');
        if (currentInputType === 'globe' && fileInput && fileInput.files.length > 0
            && fileInput.files[0].size <= MAX_UPLOAD_BYTES) {
            formData.append('file', fileInput.files[0]);
        }

        const response = await fetch('/api/preview', {
            method: 'POST',
            body: formData
        });
        const data = await response.json();
        if (data.status === 'success') {
            previewImg.src = data.preview_url + "?t=" + new Date().getTime();
        }
    } catch (err) {
        console.error("Preview failed:", err);
    } finally {
        loading.classList.add('hidden');
    }
}

async function fetchPresets() {
    try {
        const response = await fetch('/api/presets');
        const presets = await response.json();
        presetMetaMap = presets || {};
        const select = document.getElementById('preset-select');
        
        for (const [key, meta] of Object.entries(presetMetaMap)) {
            const option = document.createElement('option');
            option.value = key;
            option.textContent = (typeof meta === 'string') ? meta : meta.label;
            select.appendChild(option);
        }
    } catch (err) {
        console.error("Failed to fetch presets:", err);
    }
}

function applyPresetDefaults(presetKey) {
    const descEl = document.getElementById('preset-desc');
    const meta = presetMetaMap[presetKey];
    if (!meta || typeof meta !== 'object') {
        if (descEl) {
            descEl.textContent = '';
            descEl.classList.add('hidden');
        }
        return;
    }

    if (descEl) {
        if (meta.description) {
            descEl.textContent = meta.description;
            descEl.classList.remove('hidden');
        } else {
            descEl.classList.add('hidden');
        }
    }

    if (typeof meta.center_lon === 'number') {
        document.getElementById('offset-lon').value = meta.center_lon;
        document.getElementById('lon-offset-val').innerText = meta.center_lon;
    }
    if (typeof meta.center_lat === 'number') {
        document.getElementById('offset-lat').value = meta.center_lat;
        document.getElementById('lat-offset-val').innerText = meta.center_lat;
    }
    if (typeof meta.mag_limit === 'number') {
        document.getElementById('mag-limit').value = meta.mag_limit;
        document.getElementById('mag-value').innerText = `${meta.mag_limit}`;
    }
}

function setInputType(type) {
    currentInputType = type;
    document.getElementById('type-globe').classList.toggle('active', type === 'globe');
    document.getElementById('type-stars').classList.toggle('active', type === 'stars');
    
    document.getElementById('globe-options').classList.toggle('hidden', type !== 'globe');
    document.getElementById('stars-options').classList.toggle('hidden', type !== 'stars');
    
    // スライダーをリセット
    const lonSlider = document.getElementById('offset-lon');
    const latSlider = document.getElementById('offset-lat');
    lonSlider.value = 0;
    latSlider.value = 0;
    document.getElementById('lon-offset-val').innerText = '0';
    document.getElementById('lat-offset-val').innerText = '0';

    // プレビューを即時更新
    updatePreview();
}

function getGoreSegments() {
    const sel = document.getElementById('gore-segments');
    if (!sel) return 12;
    if (sel.value === 'custom') {
        const v = parseInt(document.getElementById('gore-segments-custom').value, 10);
        return Math.max(3, Math.min(72, isNaN(v) ? 12 : v));
    }
    return parseInt(sel.value, 10) || 12;
}

function onGoreSegmentsChange() {
    const sel = document.getElementById('gore-segments');
    const wrap = document.getElementById('gore-custom-wrap');
    if (wrap) wrap.classList.toggle('hidden', sel.value !== 'custom');
    updateTargetSize();
}

function onShapeChange() {
    const shape = document.getElementById('shape-select').value;
    const methodSelect = document.getElementById('method-select');
    const goreOptions = document.getElementById('gore-options');

    if (shape === 'gores') {
        methodSelect.value = 'bfs';
        methodSelect.disabled = true;
        if (goreOptions) goreOptions.classList.remove('hidden');
    } else {
        methodSelect.disabled = false;
        if (goreOptions) goreOptions.classList.add('hidden');
    }
    updateTargetSize();
}

// 辺長 = 係数 × 目標直径（外接球直径基準。ジオメトリ実測値: 外接球半径R=1の辺長/2）
const EDGE_COEFF = {
    tetrahedron: [0.816497],
    cube: [0.577350],
    parallelepiped: [0.371391, 0.557086, 0.742782],
    octahedron: [0.707107],
    dodecahedron: [0.356822],
    icosahedron: [0.525731],
    truncated_icosahedron: [0.201774],
    gores: [Math.PI / 12],  // 舟型1枚の赤道幅
};

function updateTargetSize() {
    const readout = document.getElementById('edge-length-readout');
    if (!readout) return;
    const shape = document.getElementById('shape-select').value;
    const d = parseFloat(document.getElementById('target-diameter').value);
    const coeffs = EDGE_COEFF[shape];
    if (!coeffs || !(d > 0)) {
        readout.textContent = '辺長: -';
        return;
    }
    const label = shape === 'gores' ? '舟型1枚の赤道幅' : '辺長';
    const effCoeffs = shape === 'gores' ? [Math.PI / getGoreSegments()] : coeffs;
    const parts = effCoeffs.map(c => `約 ${(c * d).toFixed(2)} cm`);
    readout.textContent = `${label}: ${parts.join(' / ')}`;
}

function updateProgressUI(percent, message) {
    const pct = Math.max(0, Math.min(100, Math.round(percent || 0)));
    const loadingText = document.getElementById('loading-text');
    const barFill = document.getElementById('progress-bar-fill');
    const pctText = document.getElementById('progress-percent');
    if (loadingText && message) loadingText.textContent = message;
    if (barFill) barFill.style.width = `${pct}%`;
    if (pctText) pctText.textContent = `${pct}%`;
}

async function pollJobStatus(jobId) {
    const startTime = Date.now();
    let consecutiveErrors = 0;

    while (true) {
        await new Promise(resolve => setTimeout(resolve, 250));
        const elapsed = Math.floor((Date.now() - startTime) / 1000);

        try {
            const res = await fetch(`/api/jobs/${jobId}?t=${Date.now()}`, { cache: 'no-store' });
            if (!res.ok) {
                throw new Error(`Status check failed (${res.status})`);
            }
            const job = await res.json();
            consecutiveErrors = 0;

            const pct = typeof job.progress === 'number' ? job.progress : 0;
            const stageMsg = job.message || '展開図を生成中...';

            if (job.status === 'success') {
                updateProgressUI(100, '画像を読み込み中...');
                return job;
            }
            if (job.status === 'error') {
                throw new Error(job.message || "サーバー側でエラーが発生しました");
            }
            updateProgressUI(pct, elapsed >= 2 ? `${stageMsg} (${elapsed}秒)` : stageMsg);
        } catch (err) {
            // 明確なサーバーエラー以外は一時的な通信揺らぎとして数回リトライ
            if (err.message && !err.message.includes('Load failed') && !err.message.includes('Failed to fetch') && !err.message.includes('Status check failed')) {
                throw err;
            }
            consecutiveErrors++;
            if (consecutiveErrors >= 5) {
                throw err;
            }
        }
    }
}

async function runProjection() {
    const runBtn = document.getElementById('run-btn');
    const loading = document.getElementById('loading-overlay');
    const emptyState = document.getElementById('empty-state');
    const resultImg = document.getElementById('result-image');
    const actionsBar = document.getElementById('actions-bar');

    console.log("Starting runProjection...");
    const originalBtnText = runBtn.textContent;
    const previewCard = document.querySelector('#panel-decode .preview-card');
    try {
        currentJobId = null;
        currentDownloadUrls = {};
        runBtn.disabled = true;
        runBtn.textContent = '⏳ 生成中...';
        updateProgressUI(0, '展開図を生成中...');
        loading.classList.remove('hidden');
        emptyState.classList.add('hidden');
        resultImg.classList.add('hidden');
        actionsBar.classList.add('hidden');

        // スマホなど狭い画面ではプログレス・出力結果エリアへ自動スクロール
        if (previewCard && window.innerWidth <= 900) {
            previewCard.scrollIntoView({ behavior: 'smooth', block: 'center' });
        }

        const formData = new FormData();
        
        // Helper function to safely get element value
        const getVal = (id) => {
            const el = document.getElementById(id);
            if (!el) throw new Error(`Element not found: ${id}`);
            return el.value;
        };
        const getCheck = (id) => {
            const el = document.getElementById(id);
            if (!el) throw new Error(`Element not found: ${id}`);
            return el.checked;
        };

        console.log("Gathering basic parameters...");
        formData.append('shape', getVal('shape-select'));
        formData.append('gore_segments', getGoreSegments());
        formData.append('method', getVal('method-select'));
        formData.append('scale', getVal('scale-input'));
        formData.append('speedup', getVal('speedup-input'));
        formData.append('input_type', currentInputType);
        formData.append('split_cols', getVal('split-cols'));
        formData.append('split_rows', getVal('split-rows'));
        
        if (currentInputType === 'globe') {
            console.log("Mode: Globe");
            const fileInput = document.getElementById('image-upload');
            if (fileInput && fileInput.files.length > 0) {
                if (fileInput.files[0].size > MAX_UPLOAD_BYTES) {
                    throw new Error(UPLOAD_TOO_LARGE_MSG);
                }
                formData.append('file', fileInput.files[0]);
            }
        } else {
            console.log("Mode: Planetarium");
            formData.append('preset', getVal('preset-select'));
            formData.append('only_preset', getCheck('only-preset'));
            formData.append('mag_limit', getVal('mag-limit'));
            formData.append('show_names', getCheck('show-names'));
            formData.append('show_constellation_names', getCheck('show-constellation-names'));
            formData.append('invert_star', getCheck('invert-star'));
            formData.append('quality', getVal('quality-select'));
        }
        
        formData.append('offset_lon', getVal('offset-lon'));
        formData.append('offset_lat', getVal('offset-lat'));
        formData.append('flip_vertical', getCheck('flip-vertical'));
        formData.append('decorate_sheet', getCheck('decorate-sheet'));
        formData.append('draw_tabs', getCheck('draw-tabs'));
        formData.append('draw_border', getCheck('draw-border'));
        formData.append('sheet_title', getVal('sheet-title'));
        
        console.log("Gathering grid parameters...");
        formData.append('add_grid', getCheck('add-grid'));
        formData.append('lat_interval', getVal('lat-interval'));
        formData.append('lon_interval', getVal('lon-interval'));

        console.log("Sending request to /api/project...");
        const response = await fetch('/api/project', {
            method: 'POST',
            body: formData
        });
        
        if (!response.ok) {
            const errorText = await response.text();
            let msg = errorText;
            try { const j = JSON.parse(errorText); if (j.detail) msg = j.detail; } catch (_) {}
            throw new Error(`Server returned ${response.status}: ${msg}`);
        }

        let data = await response.json();
        console.log("Response received:", data);

        if (data.status === 'accepted' && data.job_id) {
            data = await pollJobStatus(data.job_id);
        }
        
        if (data.status === 'success') {
            currentJobId = data.job_id || null;
            currentDownloadUrls = {
                jpg: data.jpg_url || (currentJobId ? `/api/jobs/${currentJobId}/download?format=jpg` : null),
                pdf: data.pdf_url || (currentJobId ? `/api/jobs/${currentJobId}/download?format=pdf` : null),
            };
            const imageUrl = data.image_url + "?t=" + new Date().getTime();
            await new Promise((resolve, reject) => {
                resultImg.onload = () => resolve();
                resultImg.onerror = () => reject(new Error("出力画像の読み込みに失敗しました"));
                resultImg.src = imageUrl;
            });
            resultImg.classList.remove('hidden');
            actionsBar.classList.remove('hidden');
        } else {
            throw new Error(data.message || "Unknown server error");
        }
    } catch (err) {
        console.error("Error in runProjection:", err);
        alert("エラーが発生しました:\n" + err.message);
        emptyState.classList.remove('hidden');
    } finally {
        runBtn.disabled = false;
        runBtn.textContent = originalBtnText;
        loading.classList.add('hidden');
    }
}

async function downloadImage(format) {
    const downloadUrl =
        currentDownloadUrls[format] ||
        (currentJobId ? `/api/jobs/${currentJobId}/download?format=${format}` : null);
    if (!downloadUrl) {
        alert("保存対象の出力が見つかりません。先に展開図を作成してください。");
        return;
    }

    const btn = document.getElementById(`btn-download-${format}`);
    const originalText = btn ? btn.textContent : '';
    try {
        if (btn) {
            btn.disabled = true;
            btn.textContent = format === 'pdf' ? '⏳ PDF生成中...' : '⏳ JPG生成中...';
        }

        const response = await fetch(downloadUrl, { cache: 'no-store' });
        if (!response.ok) {
            let errMsg = `ダウンロードに失敗しました (${response.status})`;
            try {
                const errJson = await response.json();
                if (errJson && errJson.message) errMsg = errJson.message;
            } catch (_) {
                // JSONでないエラー応答は既定メッセージを使用
            }
            throw new Error(errMsg);
        }

        let filename = `historica_unfold.${format}`;
        const disposition = response.headers.get('Content-Disposition') || '';
        const match = disposition.match(/filename="?([^";]+)"?/i);
        if (match && match[1]) {
            filename = match[1];
        }

        const blob = await response.blob();
        const blobUrl = URL.createObjectURL(blob);
        const link = document.createElement('a');
        link.href = blobUrl;
        link.download = filename;
        document.body.appendChild(link);
        link.click();
        document.body.removeChild(link);
        setTimeout(() => URL.revokeObjectURL(blobUrl), 1000);
    } catch (err) {
        console.error(`Download (${format}) failed:`, err);
        alert(`${format.toUpperCase()}の保存中にエラーが発生しました:\n${err.message}`);
    } finally {
        if (btn) {
            btn.disabled = false;
            btn.textContent = originalText;
        }
    }
}
