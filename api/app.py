# Required imports for the API
import os  # For environment variable access
import re  # For regular expressions (filename validation)
import subprocess  # For executing external commands (piper and ffmpeg)
import time
import zipfile
import uuid  # For generating unique IDs for files

from pathlib import Path  # For file path handling
from typing import Optional, List, Dict, Any  # For optional types in Python
from fastapi import FastAPI, HTTPException, Header, BackgroundTasks  # Web framework and HTTP error handling
from fastapi.responses import HTMLResponse, FileResponse  # HTML and file responses
from pydantic import BaseModel, Field  # Data model validation

# =========================
# Configuration (paths/env)
# =========================

# Directory configuration from environment variables (with default values)
# PIPER_VOICES_DIR: Directory where voice models (.onnx) are stored
PIPER_VOICES_DIR = Path(os.environ.get("PIPER_VOICES_DIR", "/data/piper_voices"))
# OUT_DIR: Directory where final MP3 files are saved
OUT_DIR = Path(os.environ.get("TTS_OUTPUT_DIR", "/data/output"))
# TMP_DIR: Temporary directory for intermediate WAV files
TMP_DIR = Path(os.environ.get("TTS_TMP_DIR", "/data/tmp"))
# PUBLIC_BASE_URL: Public base URL for generating download links
PUBLIC_BASE_URL = os.environ.get("PUBLIC_BASE_URL", "http://localhost:8080")
# API_KEY: API key for authentication (empty = development mode without authentication)
API_KEY = os.environ.get("TTS_API_KEY", "")

# Create directories if they don't exist
OUT_DIR.mkdir(parents=True, exist_ok=True)
TMP_DIR.mkdir(parents=True, exist_ok=True)

# To concatenate WAV files with precision (and so FFmpeg concat works without surprises),
# we normalize all segments to a fixed format.
# You can adjust these defaults with env vars if you want:
#   TTS_WAV_SR=22050  (sample rate)
#   TTS_WAV_CH=1      (channels)
TARGET_SR = int(os.environ.get("TTS_WAV_SR", "22050"))
TARGET_CH = int(os.environ.get("TTS_WAV_CH", "1"))

# Regular expression to sanitize filenames (only allows letters, numbers, dots, hyphens and underscores)
SAFE_NAME = re.compile(r"[^a-zA-Z0-9._-]+")

# FastAPI application initialization
app = FastAPI(title="TTS Lite (Piper)")

BATCH_JOBS: Dict[str, Dict[str, Any]] = {}

# ====================================
# Auth helper (X-API-Key) (unchanged)
# ====================================

def require_api_key(x_api_key: Optional[str]):
    # If API key env var is unset, allow all (dev mode).
    if not API_KEY:
        return
    if x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Unauthorized (missing or invalid X-API-Key)")

# ===========================================
# Execution helpers (piper/ffmpeg) + WAV
# ===========================================

def _run(cmd: list[str], *, input_bytes: Optional[bytes] = None, err_label: str = "command"):
    """
    Executes an external command and converts errors to HTTP 500 with stderr.
    """
    try:
        subprocess.run(
            cmd,
            input=input_bytes,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
    except subprocess.CalledProcessError as e:
        raise HTTPException(
            status_code=500,
            detail=f"{err_label} failed: {e.stderr.decode(errors='ignore')}",
        )

def _piper_to_wav(model_path: Path, text: str, wav_out: Path, length_scale: Optional[float]):
    """
    Execute Piper: text -> WAV.
    """
    cmd = ["python", "-m", "piper", "--model", str(model_path), "--output_file", str(wav_out)]
    if length_scale is not None:
        cmd += ["--length-scale", str(length_scale)]
    _run(cmd, input_bytes=text.encode("utf-8"), err_label="piper")

def _normalize_wav(wav_in: Path, wav_out: Path):
    """
    Normalizes WAV to fixed SR/CH/PCM for stable concatenation.
    """
    _run(
        [
            "ffmpeg", "-y",
            "-i", str(wav_in),
            "-ac", str(TARGET_CH),
            "-ar", str(TARGET_SR),
            "-c:a", "pcm_s16le",
            str(wav_out),
        ],
        err_label="ffmpeg(normalize)",
    )

def _make_silence_wav(wav_out: Path, duration_ms: int):
    """
    Generate a silence WAV with the exact duration (ms), SR/CH/PCM fixed.
    """
    dur = max(int(duration_ms), 0) / 1000.0
    channel_layout = "mono" if TARGET_CH == 1 else "stereo"
    _run(
        [
            "ffmpeg", "-y",
            "-f", "lavfi",
            "-i", f"anullsrc=r={TARGET_SR}:cl={channel_layout}",
            "-t", f"{dur:.3f}",
            "-ac", str(TARGET_CH),
            "-ar", str(TARGET_SR),
            "-c:a", "pcm_s16le",
            str(wav_out),
        ],
        err_label="ffmpeg(silence)",
    )

def _concat_wavs(wav_paths: list[Path], wav_out: Path):
    """
    Concatenates WAVs in order using concat demuxer.
    Requires all to have the same format (that's why we normalize).
    """
    list_file = wav_out.with_suffix(".concat.txt")
    lines = [f"file '{str(p)}'\n" for p in wav_paths]
    list_file.write_text("".join(lines), encoding="utf-8")
    try:
        _run(
            [
                "ffmpeg", "-y",
                "-f", "concat",
                "-safe", "0",
                "-i", str(list_file),
                "-c:a", "pcm_s16le",
                str(wav_out),
            ],
            err_label="ffmpeg(concat)",
        )
    finally:
        list_file.unlink(missing_ok=True)

# =========================
# Modelos API (Request)
# =========================

class TTSRequest(BaseModel):
    model: str = Field(..., description="Model filename in piper_voices dir (must end with .onnx)")  # Voice model filename (.onnx)
    text: str = Field(..., min_length=1, max_length=8000)  # Text to convert (between 1 and 8000 characters)
    basename: Optional[str] = Field(None, description="Output filename base (optional)")  # Optional base name for output file
    length_scale: Optional[float] = Field(None, ge=0.5, le=2.0)  # Optional speech speed (0.5 to 2.0, where 1.0 is normal)
    mp3_quality: Optional[int] = Field(None, ge=0, le=9, description="MP3 VBR quality for libmp3lame (-q:a). 0 best, 9 smallest.")
    volume_pct: Optional[int] = Field(None, ge=10, le=300, description="Output volume percent (100 = unchanged).")
    pitch_pct: Optional[int] = Field(None, ge=50, le=150, description="Pitch percent (100 = unchanged).")
    pause_between_lines_ms: Optional[int] = Field(
        None,
        ge=0,
        le=5000,
        description="Exact pause inserted between lines (ms). If provided and text is multiline, TTS runs per line and concatenates WAV + silence, then encodes once.",
    )

class BatchItem(BaseModel):
    text: str = Field(..., min_length=1, max_length=8000)

class BatchParams(BaseModel):
    pause_between_lines_ms: Optional[int] = Field(None, ge=0, le=800)
    length_scale: Optional[float] = Field(None, ge=0.5, le=2.0)
    mp3_quality: Optional[int] = Field(None, ge=0, le=9)
    volume_pct: Optional[int] = Field(None, ge=10, le=300)
    pitch_pct: Optional[int] = Field(None, ge=50, le=150)

class BatchRequest(BaseModel):
    model: str
    items: List[BatchItem]
    basename_prefix: Optional[str] = Field("batch", description="Prefix for generated files")
    params: Optional[BatchParams] = None
    make_srt: Optional[bool] = False
    make_zip: Optional[bool] = True
    async_mode: Optional[bool] = False  # if true -> job_id

class BatchFileResult(BaseModel):
    basename: str
    filename: str
    download_url: str

class BatchResponse(BaseModel):
    job_id: Optional[str] = None
    status: str
    results: List[BatchFileResult] = []
    zip_filename: Optional[str] = None
    zip_download_url: Optional[str] = None  

# =========================
# API Endpoints
# =========================

def _run_one_tts_like_request(model: str, text: str, basename: str, params: Optional[BatchParams]) -> Dict[str, str]:
    req = TTSRequest(
        model=model,
        text=text,
        basename=basename,
        length_scale=(params.length_scale if params else None),
        pause_between_lines_ms=(params.pause_between_lines_ms if params else None),
        mp3_quality=(params.mp3_quality if params else None),
        volume_pct=(params.volume_pct if params else None),
        pitch_pct=(params.pitch_pct if params else None),
    )

    # DO NOT call the /tts endpoint from here.
    # Call the core function (created below).
    return tts_core(req)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "voices_dir": str(PIPER_VOICES_DIR),
        "base_url": PUBLIC_BASE_URL,
        "auth": "x-api-key" if API_KEY else "disabled",
        "wav_target_sr": TARGET_SR,
        "wav_target_ch": TARGET_CH,
    }

@app.get("/voices")
def voices(x_api_key: Optional[str] = Header(default=None)):
    require_api_key(x_api_key)
    models = sorted([p.name for p in PIPER_VOICES_DIR.glob("*.onnx")])
    return {"voices": models}

@app.post("/tts")
def tts(req: TTSRequest, x_api_key: Optional[str] = Header(default=None)):
    require_api_key(x_api_key)
    return tts_core(req)

def tts_core(req: TTSRequest) -> Dict[str, str]:
    # Validation: model must end with .onnx
    if not req.model.endswith(".onnx"):
        raise HTTPException(status_code=400, detail="model must end with .onnx")

    # Model path validation to prevent path traversal attacks
    model_path = (PIPER_VOICES_DIR / req.model).resolve()
    if not str(model_path).startswith(str(PIPER_VOICES_DIR.resolve())):
        raise HTTPException(status_code=400, detail="Invalid model path")
    if not model_path.exists():
        raise HTTPException(status_code=404, detail=f"Model not found: {req.model}")

    # Generate base filename
    base = req.basename or f"tts_{uuid.uuid4().hex[:10]}"
    base = SAFE_NAME.sub("_", base).strip("_")

    # Output paths
    wav_path = TMP_DIR / f"{base}.wav"
    mp3_path = OUT_DIR / f"{base}.mp3"

    # Rule: if pause_between_lines_ms is defined and there are multiple lines,
    # we do NOT make MP3 by segments. We make WAV per line + silences + concat WAV + 1 single encode.
    multiline = "\n" in req.text
    pause_ms = int(req.pause_between_lines_ms or 0)

    tmp_created: list[Path] = []

    try:
        if pause_ms > 0 and multiline:
            lines = req.text.splitlines()
            parts: list[Path] = []

            for i, line in enumerate(lines):
                line = line.strip()
                is_last = (i == len(lines) - 1)

                # 1) If there is text in the line: generate WAV per line
                if line:
                    raw_wav = TMP_DIR / f"{base}_seg_{i:03d}.raw.wav"
                    norm_wav = TMP_DIR / f"{base}_seg_{i:03d}.wav"
                    _piper_to_wav(model_path, line, raw_wav, req.length_scale)
                    tmp_created.extend([raw_wav, norm_wav])
                    _normalize_wav(raw_wav, norm_wav)
                    parts.append(norm_wav)

                # 2) Insert exact silence between lines (even if the line is empty)
                if not is_last and pause_ms > 0:
                    sil_wav = TMP_DIR / f"{base}_sil_{i:03d}.wav"
                    _make_silence_wav(sil_wav, pause_ms)
                    tmp_created.append(sil_wav)
                    parts.append(sil_wav)

            if not parts:
                raise HTTPException(status_code=400, detail="Text contains no speakable lines.")

            # 3) Concat WAVs (text + silences) to a single final WAV
            _concat_wavs(parts, wav_path)
            tmp_created.append(wav_path)

        else:
            # Original behavior: Piper on entire text in a single WAV
            _piper_to_wav(model_path, req.text, wav_path, req.length_scale)
            tmp_created.append(wav_path)

        # 4) Encode MP3 ONCE
        q = int(req.mp3_quality if req.mp3_quality is not None else 3)
        vol_pct = int(req.volume_pct if req.volume_pct is not None else 100)
        pitch_pct = int(req.pitch_pct if req.pitch_pct is not None else 100)

        filters = []

        # volume
        if vol_pct != 100:
            filters.append(f"volume={vol_pct/100.0:.3f}")

        # pitch (keep duration roughly the same by compensating tempo)
        if pitch_pct != 100:
            pitch = pitch_pct / 100.0
            tempo = 1.0 / pitch
            # atempo supports 0.5-2.0 per filter. clamp by chaining if needed.
            if tempo < 0.5 or tempo > 2.0:
                # chain multiple atempo filters to keep each within range
                tempos = []
                t = tempo
                while t < 0.5:
                    tempos.append(0.5)
                    t /= 0.5
                while t > 2.0:
                    tempos.append(2.0)
                    t /= 2.0
                tempos.append(t)
                atempo_chain = ",".join([f"atempo={x:.6f}" for x in tempos])
            else:
                atempo_chain = f"atempo={tempo:.6f}"

            filters.append(
                f"asetrate={TARGET_SR}*{pitch:.6f},aresample={TARGET_SR},{atempo_chain}"
            )

        ffmpeg_cmd = ["ffmpeg", "-y", "-i", str(wav_path)]
        if filters:
            ffmpeg_cmd += ["-filter:a", ",".join(filters)]
        ffmpeg_cmd += ["-codec:a", "libmp3lame", "-q:a", str(q), str(mp3_path)]

        _run(ffmpeg_cmd, err_label="ffmpeg(mp3)")

    finally:
        # Clean up temporary files (intermediate WAVs)
        for p in tmp_created:
            p.unlink(missing_ok=True)

    filename = mp3_path.name
    return {
        "basename": base,
        "filename": filename,
        "download_url": f"{PUBLIC_BASE_URL}/download/{filename}",
        "model": req.model,
    }

def _batch_worker(job_id: str, req: BatchRequest):
    try:
        BATCH_JOBS[job_id]["status"] = "running"
        results: List[Dict[str, str]] = []

        prefix = SAFE_NAME.sub("_", (req.basename_prefix or "batch")).strip("_") or "batch"

        for i, item in enumerate(req.items, start=1):
            base = f"{prefix}_{i:03d}"
            out = _run_one_tts_like_request(req.model, item.text, base, req.params)
            results.append({
                "basename": out["basename"],
                "filename": out["filename"],
                "download_url": out["download_url"],
            })

        zip_filename = None
        zip_url = None

        if req.make_zip:
            zip_filename = f"{prefix}_{job_id[:8]}.zip"
            zip_path = OUT_DIR / zip_filename
            with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as z:
                for r in results:
                    z.write(OUT_DIR / r["filename"], arcname=r["filename"])
            zip_url = f"{PUBLIC_BASE_URL}/downloadzip/{zip_filename}"

        BATCH_JOBS[job_id]["status"] = "done"
        BATCH_JOBS[job_id]["results"] = results
        BATCH_JOBS[job_id]["zip_filename"] = zip_filename
        BATCH_JOBS[job_id]["zip_download_url"] = zip_url

    except Exception as e:
        BATCH_JOBS[job_id]["status"] = "error"
        BATCH_JOBS[job_id]["error"] = str(e)


@app.post("/batch", response_model=BatchResponse)
def batch(req: BatchRequest, background_tasks: BackgroundTasks, x_api_key: Optional[str] = Header(default=None)):
    require_api_key(x_api_key)

    if not req.model.endswith(".onnx"):
        raise HTTPException(status_code=400, detail="model must end with .onnx")

    model_path = (PIPER_VOICES_DIR / req.model).resolve()
    if not str(model_path).startswith(str(PIPER_VOICES_DIR.resolve())):
        raise HTTPException(status_code=400, detail="Invalid model path")
    if not model_path.exists():
        raise HTTPException(status_code=404, detail=f"Model not found: {req.model}")

    if not req.items or len(req.items) < 1:
        raise HTTPException(status_code=400, detail="items[] is empty")

    job_id = uuid.uuid4().hex
    BATCH_JOBS[job_id] = {
        "status": "queued",
        "created_at": int(time.time()),
        "results": [],
    }

    # async mode
    if req.async_mode:
        background_tasks.add_task(_batch_worker, job_id, req)
        return BatchResponse(job_id=job_id, status="queued")

    # sync mode: run now and return
    _batch_worker(job_id, req)
    job = BATCH_JOBS[job_id]
    return BatchResponse(
        job_id=job_id,
        status=job.get("status", "unknown"),
        results=[BatchFileResult(**r) for r in job.get("results", [])],
        zip_filename=job.get("zip_filename"),
        zip_download_url=job.get("zip_download_url"),
    )


@app.get("/batch/status/{job_id}", response_model=BatchResponse)
def batch_status(job_id: str, x_api_key: Optional[str] = Header(default=None)):
    require_api_key(x_api_key)
    job = BATCH_JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="job_id not found")

    return BatchResponse(
        job_id=job_id,
        status=job.get("status", "unknown"),
        results=[BatchFileResult(**r) for r in job.get("results", [])],
        zip_filename=job.get("zip_filename"),
        zip_download_url=job.get("zip_download_url"),
    )

@app.get("/download/{filename}")
def download(filename: str, x_api_key: Optional[str] = Header(default=None)):
    require_api_key(x_api_key)

    # Basic validation: do not allow slashes in the name and must end with .mp3
    if "/" in filename or "\\" in filename or not filename.endswith(".mp3"):
        raise HTTPException(status_code=400, detail="Invalid filename")

    target = (OUT_DIR / filename).resolve()
    if not str(target).startswith(str(OUT_DIR.resolve())):
        raise HTTPException(status_code=400, detail="Invalid filename")
    if not target.exists():
        raise HTTPException(status_code=404, detail="File not found")

    return FileResponse(path=target, media_type="audio/mpeg", filename=filename)

@app.get("/downloadzip/{filename}")
def download_zip(filename: str, x_api_key: Optional[str] = Header(default=None)):
    require_api_key(x_api_key)

    if "/" in filename or "\\" in filename or not filename.endswith(".zip"):
        raise HTTPException(status_code=400, detail="Invalid filename")

    target = (OUT_DIR / filename).resolve()
    if not str(target).startswith(str(OUT_DIR.resolve())):
        raise HTTPException(status_code=400, detail="Invalid filename")
    if not target.exists():
        raise HTTPException(status_code=404, detail="File not found")

    return FileResponse(path=target, media_type="application/zip", filename=filename)


# =========================
# Embedded UI (unchanged for now)
# =========================

UI_HTML = rf"""
<!doctype html>
<html>
<head>
  <!-- Meta tags for character encoding and responsive design -->
  <meta charset="utf-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1"/>
  <title>TTS Lite</title>
  <style>
    /* CSS Variables: Color scheme for dark theme UI */
    /* Adjust these colors to customize the UI appearance */
    :root {{
      --bg: #142237;           /* Main background color (used in body gradient) */
      --card: #121a27;         /* Card/container background (darker than bg) */
      --muted: #fbfdff;        /* Muted text color (labels, secondary text, placeholders) */
      --text: #fdfdfd;         /* Primary text color (main content, headings) */
      --accent: #7aa2ff;       /* Accent color (active tabs, primary buttons, highlights) */
      --border: #22324a;       /* Border color (cards, inputs, dividers) */
      --good: #40c057;         /* Success/positive color (good status badges) */
      --bad: #ff6b6b;          /* Error/negative color (bad status badges, danger buttons) */
    }}
    /* Main body styling with gradient background */
    body {{
      margin: 0; padding: 0;
      font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, Arial;
      background: radial-gradient(1200px 600px at 20% 0%, #101a2d, var(--bg));
      color: var(--text);
    }}
    /* Container wrapper with max width for centered layout */
    .wrap {{ max-width: 1100px; margin: 0 auto; padding: 24px; }}
    /* Top header section with brand and base URL */
    .top {{
      display:flex; gap:14px; align-items:center; justify-content:space-between; flex-wrap:wrap;
      margin-bottom: 14px;
    }}
    /* Brand section with title and subtitle */
    .brand {{
      display:flex; flex-direction:column;
    }}
    .brand h1 {{ margin:0; font-size: 22px; letter-spacing: 0.2px; }}
    .brand .sub {{ color: var(--muted); font-size: 13px; margin-top: 4px; }}
    .pill {{
      display:inline-flex; gap:8px; align-items:center;
      padding: 8px 12px; border: 1px solid var(--border); border-radius: 999px;
      background: rgba(255,255,255,0.03); color: var(--muted);
      font-size: 12px;
    }}
    /* Grid layout: main content area (1.2fr) and sidebar (0.8fr) */
    .grid {{
      display:grid; grid-template-columns: 1.2fr 0.8fr; gap: 16px;
    }}
    @media (max-width: 980px) {{
      .grid {{ grid-template-columns: 1fr; }}
    }}
    .card {{
      border: 1px solid var(--border);
      background: linear-gradient(180deg, rgba(255,255,255,0.03), rgba(255,255,255,0.01));
      border-radius: 16px;
      padding: 16px;
      box-shadow: 0 10px 30px rgba(0,0,0,0.25);
    }}
    /* Tab navigation container */
    .tabs {{
      display:flex; gap: 8px; flex-wrap:wrap;
      margin-bottom: 12px;
    }}
    .tab {{
      padding: 8px 12px; border-radius: 999px;
      border: 1px solid var(--border);
      background: rgba(255,255,255,0.02);
      color: var(--muted);
      cursor:pointer;
      user-select:none;
      font-size: 13px;
    }}
    /* Active tab styling with accent color */
    .tab.active {{
      border-color: rgba(122,162,255,0.55);
      background: rgba(122,162,255,0.15);
      color: var(--text);
    }}
    label {{ display:block; font-size: 12px; color: var(--muted); margin-bottom: 6px; }}
    input, select, textarea {{
      width: 100%;
      border-radius: 12px;
      border: 1px solid var(--border);
      background: rgba(0,0,0,0.25);
      color: var(--text);
      padding: 10px 12px;
      outline: none;
      box-sizing: border-box;
    }}
    /* Textarea specific styling with minimum height */
    textarea {{ min-height: 220px; resize: vertical; }}
    /* Row container for horizontal form layouts */
    .row {{ display:flex; gap: 10px; flex-wrap:wrap; }}
    .row > .col {{ flex: 1;       min-width: 220px; }}
    /* Button row container for action buttons */
    .btnrow {{ display:flex; gap: 10px; flex-wrap: wrap; align-items:center; margin-top: 12px; }}
    button {{
      border: 1px solid rgba(122,162,255,0.55);
      background: rgba(122,162,255,0.16);
      color: var(--text);
      padding: 10px 14px;
      border-radius: 12px;
      cursor: pointer;
      font-weight: 600;
      letter-spacing: 0.2px;
    }}
    /* Secondary button styling with muted colors */
    button.secondary {{
      border-color: var(--border);
      background: rgba(255,255,255,0.03);
      color: var(--muted);
      font-weight: 600;
    }}
    button.danger {{
      border-color: rgba(255,107,107,0.55);
      background: rgba(255,107,107,0.12);
      color: var(--text);
    }}
    /* Disabled button styling */
    button:disabled {{
      opacity: 0.6;
      cursor: not-allowed;
    }}
    .status {{
      font-size: 12px; color: var(--muted);
      margin-top: 10px;
      display:flex; gap: 10px; align-items:center;       flex-wrap:wrap;
    }}
    /* Status badge styling */
    .badge {{
      font-size: 12px; padding: 4px 8px; border-radius: 999px;
      border: 1px solid var(--border); color: var(--muted);
    }}
    .badge.good {{ border-color: rgba(64,192,87,0.55); color: var(--good); }}
    .badge.bad {{ border-color: rgba(255,107,107,0.55); color: var(--bad); }}
    .history {{
      display:flex; flex-direction:column; gap: 10px;
      max-height: 520px; overflow:auto; padding-right: 6px;
    }}
    /* History item card styling */
    .hitem {{
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 12px;
      background: rgba(255,255,255,0.02);
    }}
    .hitem .meta {{
      display:flex; gap: 10px; flex-wrap:wrap; align-items:center; justify-content:space-between;
      margin-bottom: 8px;
    }}
    /* Left side of history item metadata */
    .hitem .meta .left {{ display:flex; gap: 10px; flex-wrap:wrap; align-items:center; }}
    /* Code/inline badge styling in history items */
    .hitem .meta code {{
      font-size: 12px;
      color: var(--muted);
      background: rgba(0,0,0,0.25);
      border: 1px solid var(--border);
      padding: 4px 8px;
      border-radius: 999px;
    }}
    .small {{ font-size: 12px; color: var(--muted); }}
    .mono {{
      font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", "Courier New", monospace;
    }}
    /* Copy box for displaying JSON/curl commands */
    .copybox {{
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 12px;
      background: rgba(0,0,0,0.22);
      white-space: pre-wrap;
      word-break: break-word;
    }}
    .footnote {{
      margin-top: 12px;
      font-size: 12px;
      color: var(--muted);
    }}
  </style>
</head>
<body>
  <!-- Main page wrapper -->
  <div class="wrap">
    <!-- Top header section -->
    <div class="top">
      <!-- Brand section with title and description -->
      <div class="brand">
        <h1>TTS Lite</h1>
        <div class="sub">Internal, single-user TTS (Piper) • HTTPS via HAProxy • API key protected</div>
      </div>
      <!-- Base URL display pill -->
      <div class="pill">
        <span>Base URL:</span>
        <span class="mono">{PUBLIC_BASE_URL}</span>
      </div>
    </div>

    <!-- Main content grid: left side (forms) and right side (info) -->
    <div class="grid">
      <!-- Left card: Main interaction area -->
      <div class="card">
        <!-- Tab navigation: Convert, Batch, Presets, History, Tools -->
        <div class="tabs">
          <div class="tab active" data-tab="convert">Convert</div>
          <div class="tab" data-tab="batch">Batch</div>
          <div class="tab" data-tab="presets">Presets</div>
          <div class="tab" data-tab="history">History</div>
          <div class="tab" data-tab="tools">Tools</div>
        </div>

        <!-- Convert tab: Main TTS conversion form -->
        <div id="tab-convert">
          <!-- API Key and Voice Model selection row -->
          <div class="row">
            <div class="col">
              <label>API Key (X-API-Key)</label>
              <input id="apiKey" type="password" placeholder="Paste your API key" />
            </div>
            <div class="col">
              <label>Voice model</label>
              <select id="voice"></select>
            </div>
          </div>

        <!-- MP3 Quality selection -->
        <div class="row" style="margin-top:10px">
          <div class="col">
            <label>MP3 Quality (VBR)</label>
            <select id="mp3Quality">
              <option value="0">0 (best)</option>
              <option value="1">1</option>
              <option value="2">2</option>
              <option value="3" selected>3 (default)</option>
              <option value="4">4</option>
              <option value="5">5</option>
              <option value="6">6</option>
              <option value="7">7</option>
              <option value="8">8</option>
              <option value="9">9 (smallest)</option>
             </select>
           </div>
        </div>
        
        <!-- Volume adjustment selection -->
        <div class="row" style="margin-top:10px">
          <div class="col">
            <label>Volume (%)</label>
            <select id="volumePct">
              <option value="80">80</option>
              <option value="90">90</option>
              <option value="100" selected>100 (default)</option>
              <option value="110">110</option>
              <option value="120">120</option>
              <option value="130">130</option>
            </select>
          </div>
        </div>
       
       <div class="row" style="margin-top:10px">
         <div class="col">
           <label>Pitch (%)</label>
           <select id="pitchPct">
             <option value="90">90</option>
             <option value="100" selected>100 (default)</option>
             <option value="110">110</option>
             <option value="120">120</option>
           </select>
         </div>
       </div>

        <!-- Filename, Speed, and Pause settings row -->
        <div class="row" style="margin-top:10px">
          <div class="col">
            <label>Filename (optional)</label>
           <input id="basename" type="text" placeholder="e.g. hook_001_en_f" />
          </div>

          <div class="col">
            <label>Speed (length_scale)</label>
            <select id="lengthScale">
              <option value="">Default</option>
              <option value="0.85">0.85 (faster)</option>
              <option value="0.95">0.95</option>
              <option value="1.00">1.00</option>
              <option value="1.10">1.10</option>
              <option value="1.20">1.20 (slower)</option>
            </select>
          </div>

          <div class="col">
            <label>Pause between lines (ms)</label>
            <select id="pauseBetweenLines">
              <option value="0">0 (none)</option>
              <option value="200">200</option>
              <option value="300" selected>300 </option>
              <option value="500">500</option>
              <option value="800">800</option>
            </select>
         </div>
       </div>
   
          <div style="margin-top:10px">
            <label>Text</label>
            <textarea id="text" placeholder="Paste your text here..."></textarea>
          </div>

          <div class="btnrow">
            <button id="btnLoadVoices" class="secondary" onclick="loadVoices()">Load voices</button>
            <button id="btnConvert" onclick="convert()">Convert</button>
            <button class="secondary" onclick="clearText()">Clear</button>
          </div>

          <div class="status">
            <span id="statusBadge" class="badge">idle</span>
            <span id="statusText" class="small">Ready.</span>
          </div>

          <div id="resultBox" class="card" style="margin-top:14px; display:none">
            <div class="row">
              <div class="col">
                <label>Preview</label>
                <audio id="player" controls style="width:100%"></audio>
              </div>
              <div class="col">
                <label>Download</label>
                <div class="btnrow" style="margin-top:0">
                  <button class="secondary" onclick="downloadLast()">Download MP3</button>
                  <button class="secondary" onclick="copyLastLink()">Copy download URL</button>
                </div>
                <div class="footnote">
                  Download is fetched with the API key header (URL alone won’t work without auth).
                </div>
              </div>
            </div>
          </div>
        </div>

        <!-- Batch tab: Process multiple texts at once -->
        <div id="tab-batch" style="display:none">
          <!-- Batch prefix and options row -->
          <div class="row">
            <div class="col">
              <label>Basename prefix</label>
              <input id="batchPrefix" type="text" placeholder="e.g. week01_en" value="batch" />
            </div>
            <div class="col">
              <label>Options</label>
              <div class="row">
                <div class="col">
                  <label style="display:flex; gap:8px; align-items:center">
                    <input id="batchZip" type="checkbox" checked style="width:auto" />
                    Make ZIP
                  </label>
                </div>
                <div class="col">
                  <label style="display:flex; gap:8px; align-items:center">
                    <input id="batchAsync" type="checkbox" style="width:auto" />
                    Async (job_id)
                  </label>
                </div>
              </div>
            </div>
          </div>

          <!-- Batch text input: Multiple blocks separated by blank lines or --- -->
          <div style="margin-top:10px">
            <label>Batch blocks (separate blocks by blank line)</label>
            <textarea id="batchText" placeholder="Block 1 line 1&#10;Block 1 line 2&#10;&#10;---&#10;Block 2 line 1&#10;Block 2 line 2"></textarea>
          </div>

          <!-- Batch action buttons -->
          <div class="btnrow">
            <button id="btnBatch" onclick="generateBatch()">Generate Batch</button>
            <button class="secondary" onclick="clearBatch()">Clear</button>
          </div>

          <!-- Batch status indicator -->
          <div class="status">
            <span id="batchStatusBadge" class="badge">idle</span>
            <span id="batchStatusText" class="small">Ready.</span>
          </div>

          <!-- Batch results container: Shows generated files and ZIP download -->
          <div id="batchResults" class="history" style="margin-top:12px"></div>
        </div>

        <!-- Presets tab: Save and load conversion presets -->
        <div id="tab-presets" style="display:none">
          <div class="row">
            <div class="col">
              <label>Preset library</label>
              <select id="presetSelect"></select>
            </div>
            <div class="col">
              <label>Preset name (for save)</label>
              <input id="presetName" type="text" placeholder="e.g. IG Hook (short)" />
            </div>
          </div>

          <div class="btnrow">
            <button class="secondary" onclick="applyPreset()">Apply preset</button>
            <button onclick="savePreset()">Save current as preset</button>
            <button class="danger" onclick="deletePreset()">Delete preset</button>
          </div>

          <div class="footnote">
            Presets are stored in your browser (localStorage) on this machine.
          </div>
        </div>

        <div id="tab-history" style="display:none">
          <div class="btnrow" style="margin-bottom:10px">
            <button class="secondary" onclick="refreshHistory()">Refresh</button>
            <button class="danger" onclick="clearHistory()">Clear history</button>
          </div>
          <div class="history" id="historyList"></div>
          <div class="footnote">
            History is stored locally in your browser (localStorage).
          </div>
        </div>

        <div id="tab-tools" style="display:none">
          <div class="row">
            <div class="col">
              <label>Copy JSON payload (for scripts)</label>
              <div id="payloadBox" class="copybox mono"></div>
              <div class="btnrow">
                <button class="secondary" onclick="copyPayload()">Copy payload</button>
              </div>
            </div>
            <div class="col">
              <label>Copy curl command</label>
              <div id="curlBox" class="copybox mono"></div>
              <div class="btnrow">
                <button class="secondary" onclick="copyCurl()">Copy curl</button>
              </div>
            </div>
          </div>
          <div class="footnote">
            Tip: keep your API key out of files. Use environment variables in scripts.
          </div>
        </div>
      </div>

      <!-- Right sidebar: Help and information card -->
      <div class="card">
        <label class="small">Quick start</label>
        <div class="small" style="line-height:1.5">
          1) Paste your <b>API key</b><br/>
          2) Click <b>Load voices</b><br/>
          3) Paste text → Convert → Preview → Download<br/><br/>
          <span class="muted">Engine:</span> Piper + FFmpeg (MP3)<br/>
          <span class="muted">Storage:</span> NFS output dir<br/>
        </div>

        <div style="margin-top:12px">
          <label class="small">Notes</label>
          <div class="small">
            • Downloads require API key header, so the UI fetches MP3 as a blob.<br/>
            • If you want “shareable download links”, we can add short-lived tokens later.<br/>
          </div>
        </div>

        <div style="margin-top:16px">
          <label class="small">Troubleshooting</label>
          <div class="small">
            • If voices list is empty → check /mnt/data/tts/piper_voices mounted and contains .onnx<br/>
            • If convert fails → check container logs<br/>
          </div>
        </div>
      </div>
    </div>
  </div>

<script>
// JavaScript: UI interaction and API communication logic

// Base URL for API calls (replaced from Python)
const BASE = "{PUBLIC_BASE_URL}";
// Store last conversion result and blob URL for preview/download
let lastResult = null;
let lastBlobUrl = null;

// localStorage keys for persisting user data (versioned for future migrations)
const LS_KEYS = {{
  presets: "ttsLite.presets.v1",
  history: "ttsLite.history.v1",
  apiKey:  "ttsLite.apiKey.v1",
}};

// Default presets loaded if user has no saved presets
const defaultPresets = [
  {{
    name: "IG Hook (short)",
    basename: "hook_001",
    lengthScale: "",
    mp3Quality: "3",
    volumePct: "100",
    pitchPct: "100",
    pauseBetweenLines: "300",
    text: "Stop scrolling. This AI trick saves me hours every week."
  }},
  {{
    name: "YouTube Intro (medium)",
    basename: "yt_intro_001",
    lengthScale: "1.00",
    text: "In this video, I’ll show you how to automate your workflow using a simple local tool."
  }},
  {{
    name: "Spanish (neutral-ish starter)",
    basename: "es_001",
    lengthScale: "1.05",
    text: "Hola. Este es un ejemplo de texto para convertir a voz localmente."
  }},
];

function setStatus(kind, msg) {{
  const badge = document.getElementById("statusBadge");
  const text = document.getElementById("statusText");
  badge.className = "badge";
  if (kind === "good") badge.classList.add("good");
  if (kind === "bad") badge.classList.add("bad");
  badge.textContent = kind;
  text.textContent = msg;
}}

function tabsInit() {{
  document.querySelectorAll(".tab").forEach(t => {{
    t.addEventListener("click", () => {{
      document.querySelectorAll(".tab").forEach(x => x.classList.remove("active"));
      t.classList.add("active");
      const name = t.dataset.tab;
      ["convert","batch","presets","history","tools"].forEach(n => {{
        document.getElementById("tab-" + n).style.display = (n === name) ? "block" : "none";
      }});
      if (name === "history") refreshHistory();
      if (name === "tools") refreshTools();
    }});
  }});
}}

// Get API key from input field
function getApiKey() {{
  return document.getElementById("apiKey").value;
}}

function persistApiKey() {{
  const k = getApiKey();
  if (k) localStorage.setItem(LS_KEYS.apiKey, k);
}}

// Restore API key from localStorage on page load
function restoreApiKey() {{
  const k = localStorage.getItem(LS_KEYS.apiKey);
  if (k) document.getElementById("apiKey").value = k;
}}

async function loadVoices() {{
  const key = getApiKey();
  if (!key) {{ setStatus("bad","Missing API key."); return; }}
  persistApiKey();
  setStatus("idle", "Loading voices...");
  const r = await fetch("/voices", {{
    headers: {{ "X-API-Key": key }}
  }});
  if (!r.ok) {{
    setStatus("bad", "Failed to load voices. Check API key.");
    return;
  }}
  const data = await r.json();
  const sel = document.getElementById("voice");
  sel.innerHTML = "";
  data.voices.forEach(v => {{
    const o = document.createElement("option");
    o.value = v;
    o.textContent = v;
    sel.appendChild(o);
  }});
  setStatus("good", "Voices loaded: " + data.voices.length);
  refreshTools();
}}

// Clear all form fields and reset to defaults
function clearText() {{
  document.getElementById("text").value = "";
  document.getElementById("basename").value = "";
  document.getElementById("lengthScale").value = "";
  document.getElementById("pauseBetweenLines").value = "300";
  document.getElementById("mp3Quality").value = "3";
  document.getElementById("volumePct").value = "100";
  document.getElementById("pitchPct").value = "100";

  setStatus("idle","Cleared.");
  refreshTools();
}}


function currentPayload() {{
  const model = document.getElementById("voice").value || "";
  const text = document.getElementById("text").value || "";
  const basename = document.getElementById("basename").value || null;

  const lengthScaleRaw = document.getElementById("lengthScale").value;
  const pauseRaw = document.getElementById("pauseBetweenLines").value;
  const volumeRaw = document.getElementById("volumePct").value;
  const pitchRaw = document.getElementById("pitchPct").value;

  const payload = {{
    model: model,
    text: text,
    basename: basename
  }};

  if (lengthScaleRaw) payload.length_scale = parseFloat(lengthScaleRaw);

  // Always send pause_between_lines_ms as an int (0/200/300/500/800)
  // Backward compatible: server ignores it if not implemented; your server now supports it.
  payload.pause_between_lines_ms = parseInt(pauseRaw || "0", 10);
  const mp3QualityRaw = document.getElementById("mp3Quality").value;
  payload.mp3_quality = parseInt(mp3QualityRaw || "3", 10);
  payload.volume_pct = parseInt(volumeRaw || "100", 10);
  payload.pitch_pct = parseInt(pitchRaw || "100", 10);

  return payload;
}}

// Update Tools tab with current payload JSON and curl command
// Called when form values change
function refreshTools() {{
  const payload = currentPayload();
  document.getElementById("payloadBox").textContent = JSON.stringify(payload, null, 2);

  const curl = [
    'curl -s "' + BASE + '/tts" \\\\',
    '  -H "Content-Type: application/json" \\\\',
    '  -H "X-API-Key: $TTS_API_KEY" \\\\',
    "  -d '" + JSON.stringify(payload).replace(/'/g, "'\\''") + "'"
  ].join("\\n");
  document.getElementById("curlBox").textContent = curl;
}}

// Main conversion function: sends text to TTS API and handles response
// 1. Validates API key and fields
// 2. Sends POST request to /tts
// 3. Downloads generated MP3 as blob
// 4. Shows preview in audio player
// 5. Saves to history
async function convert() {{
  const key = getApiKey();
  if (!key) {{ setStatus("bad","Missing API key."); return; }}
  persistApiKey();

  const payload = currentPayload();
  if (!payload.model) {{ setStatus("bad","Pick a voice model (Load voices first)."); return; }}
  if (!payload.text || payload.text.trim().length < 1) {{ setStatus("bad","Text is empty."); return; }}

  document.getElementById("btnConvert").disabled = true;
  setStatus("idle","Converting...");

  const r = await fetch("/tts", {{
    method: "POST",
    headers: {{
      "Content-Type": "application/json",
      "X-API-Key": key
    }},
    body: JSON.stringify(payload)
  }});

  if (!r.ok) {{
    const t = await r.text();
    setStatus("bad","TTS error: " + t);
    document.getElementById("btnConvert").disabled = false;
    return;
  }}

  const data = await r.json();
  lastResult = data;

  const mp3Resp = await fetch("/download/" + data.filename, {{
    headers: {{ "X-API-Key": key }}
  }});
  if (!mp3Resp.ok) {{
    setStatus("bad","Download fetch failed.");
    document.getElementById("btnConvert").disabled = false;
    return;
  }}

  const blob = await mp3Resp.blob();
  if (lastBlobUrl) URL.revokeObjectURL(lastBlobUrl);
  lastBlobUrl = URL.createObjectURL(blob);

  const player = document.getElementById("player");
  player.src = lastBlobUrl;

  document.getElementById("resultBox").style.display = "block";
  setStatus("good","Done: " + data.filename);

  pushHistory({{
    ts: Date.now(),
    filename: data.filename,
    model: data.model,
    basename: data.basename,
    mp3_quality: payload.mp3_quality,
    volume_pct: payload.volume_pct,
    pitch_pct: payload.pitch_pct,
    textPreview: (payload.text || "").slice(0, 180),
    length_scale: payload.length_scale || null,
    pause_between_lines_ms: payload.pause_between_lines_ms || 0
  }});

  document.getElementById("btnConvert").disabled = false;
  refreshTools();
}}

function setBatchStatus(kind, msg) {{
  const badge = document.getElementById("batchStatusBadge");
  const text = document.getElementById("batchStatusText");
  badge.className = "badge";
  if (kind === "good") badge.classList.add("good");
  if (kind === "bad") badge.classList.add("bad");
  badge.textContent = kind;
  text.textContent = msg;
}}

function clearBatch() {{
  document.getElementById("batchPrefix").value = "batch";
  document.getElementById("batchText").value = "";
  document.getElementById("batchZip").checked = true;
  document.getElementById("batchAsync").checked = false;
  document.getElementById("batchResults").innerHTML = "";
  setBatchStatus("idle","Cleared.");
}}

function parseBatchBlocks(raw) {{
  const s = (raw || "").replace(/\r\n/g, "\n");
  const parts = s.split(/\n\s*\n|^\s*---\s*$/gm);
  return parts.map(x => x.trim()).filter(x => x.length > 0);
  }}

function renderBatchResults(results, zipUrl) {{
  const box = document.getElementById("batchResults");
  box.innerHTML = "";

  if (zipUrl) {{
    const div = document.createElement("div");
    div.className = "hitem";
    div.innerHTML = `
      <div class="meta">
        <div class="left"><code>ZIP</code><code>${{zipUrl}}</code></div>
        <div class="left">
          <button class="secondary" onclick="downloadZip('${{zipUrl}}')">Download ZIP</button>
        </div>
      </div>
      <div class="small">ZIP requires API key header; UI will fetch as blob.</div>
    `;
    box.appendChild(div);
  }}

  results.forEach(r => {{
    const div = document.createElement("div");
    div.className = "hitem";
    div.innerHTML = `
      <div class="meta">
        <div class="left">
          <code>${{r.filename}}</code>
        </div>
        <div class="left">
          <button class="secondary" onclick="batchPreview('${{r.filename}}')">Play</button>
          <button class="secondary" onclick="batchDownload('${{r.filename}}')">Download</button>
        </div>
      </div>
      <audio id="aud_${{r.filename.replace(/[^a-zA-Z0-9]/g,'_')}}" controls style="width:100%"></audio>
    `;
    box.appendChild(div);
  }});
}}

async function fetchBlobAuthed(path) {{
  const key = getApiKey();
  const r = await fetch(path, {{
    headers: {{ "X-API-Key": key }}
  }});
  if (!r.ok) throw new Error("Fetch failed: " + path);
  return await r.blob();
}}

async function batchPreview(filename) {{
  try {{
    const blob = await fetchBlobAuthed("/download/" + filename);
    const url = URL.createObjectURL(blob);
    const id = "aud_" + filename.replace(/[^a-zA-Z0-9]/g,'_');
    const a = document.getElementById(id);
    a.src = url;
    a.play();
  }} catch (e) {{
    setBatchStatus("bad", "Preview failed: " + e);
  }}
}}

async function batchDownload(filename) {{
  try {{
    const blob = await fetchBlobAuthed("/download/" + filename);
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setBatchStatus("good", "Downloaded: " + filename);
  }} catch (e) {{
    setBatchStatus("bad", "Download failed: " + e);
  }}
}}

async function downloadZip(zipUrl) {{
  try {{
    const path = zipUrl.replace(BASE, "");
    const blob = await fetchBlobAuthed(path);
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = zipUrl.split("/").pop();
    document.body.appendChild(a);
    a.click();
    a.remove();
    setBatchStatus("good", "ZIP downloaded.");
  }} catch (e) {{
    setBatchStatus("bad", "ZIP download failed: " + e);
  }}
}}

async function pollJob(jobId) {{
  const key = getApiKey();
  while (true) {{
    const r = await fetch("/batch/status/" + jobId, {{
      headers: {{ "X-API-Key": key }}
    }});
    if (!r.ok) throw new Error("status failed");
    const data = await r.json();

    if (data.status === "running" || data.status === "queued") {{
      setBatchStatus("idle", "Job " + data.status + "...");
      await new Promise(res => setTimeout(res, 1200));
      continue;
    }}

    if (data.status === "done") {{
      setBatchStatus("good", "Batch done: " + (data.results?.length || 0) + " files");
      renderBatchResults(data.results || [], data.zip_download_url || null);
      return;
    }}

    setBatchStatus("bad", "Batch error");
    return;
  }}
}}

async function generateBatch() {{
  const key = getApiKey();
  if (!key) {{ setBatchStatus("bad","Missing API key."); return; }}
  persistApiKey();

  const model = document.getElementById("voice").value || "";
  if (!model) {{ setBatchStatus("bad","Pick a voice model (Load voices first)."); return; }}

  const blocks = parseBatchBlocks(document.getElementById("batchText").value || "");
  if (blocks.length === 0) {{ setBatchStatus("bad","No blocks found."); return; }}

  const payload = {{
    model: model,
    basename_prefix: (document.getElementById("batchPrefix").value || "batch"),
    items: blocks.map(t => ({{ text: t }})),
    params: {{
      pause_between_lines_ms: parseInt(document.getElementById("pauseBetweenLines").value || "300", 10),
      length_scale: (document.getElementById("lengthScale").value ? parseFloat(document.getElementById("lengthScale").value) : null),
      mp3_quality: parseInt(document.getElementById("mp3Quality").value || "3", 10),
      volume_pct: parseInt(document.getElementById("volumePct").value || "100", 10),
      pitch_pct: parseInt(document.getElementById("pitchPct").value || "100", 10)
    }},
    make_zip: document.getElementById("batchZip").checked,
    async_mode: document.getElementById("batchAsync").checked
  }};

  document.getElementById("btnBatch").disabled = true;
  setBatchStatus("idle", "Generating batch (" + blocks.length + " items)...");

  try {{
    const r = await fetch("/batch", {{
      method: "POST",
      headers: {{
        "Content-Type": "application/json",
        "X-API-Key": key
      }},
      body: JSON.stringify(payload)
    }});
    if (!r.ok) throw new Error(await r.text());
    const data = await r.json();

    if (data.job_id && (data.status === "queued" || data.status === "running")) {{
      setBatchStatus("idle", "Job queued: " + data.job_id);
      await pollJob(data.job_id);
    }} else {{
      setBatchStatus("good", "Batch done: " + (data.results?.length || 0) + " files");
      renderBatchResults(data.results || [], data.zip_download_url || null);
    }}
  }} catch (e) {{
    setBatchStatus("bad", "Batch failed: " + e);
  }} finally {{
    document.getElementById("btnBatch").disabled = false;
  }}
}}

function downloadLast() {{
  if (!lastResult || !lastBlobUrl) return;
  const a = document.createElement("a");
  a.href = lastBlobUrl;
  a.download = lastResult.filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
}}

async function copy(text) {{
  try {{
    await navigator.clipboard.writeText(text);
    setStatus("good","Copied to clipboard.");
  }} catch (e) {{
    setStatus("bad","Clipboard copy blocked by browser policy.");
  }}
}}

function copyLastLink() {{
  if (!lastResult) {{ setStatus("bad","Nothing generated yet."); return; }}
  copy(lastResult.download_url + "  (requires X-API-Key header)");
}}

function copyPayload() {{
  copy(document.getElementById("payloadBox").textContent);
}}

function copyCurl() {{
  copy(document.getElementById("curlBox").textContent);
}}

function getPresets() {{
  const raw = localStorage.getItem(LS_KEYS.presets);
  if (!raw) return [...defaultPresets];
  try {{
    const p = JSON.parse(raw);
    if (!Array.isArray(p) || p.length === 0) return [...defaultPresets];
    return p;
  }} catch {{
    return [...defaultPresets];
  }}
}}

function savePresets(presets) {{
  localStorage.setItem(LS_KEYS.presets, JSON.stringify(presets));
}}

function refreshPresetSelect() {{
  const presets = getPresets();
  const sel = document.getElementById("presetSelect");
  sel.innerHTML = "";
  presets.forEach((p, idx) => {{
    const o = document.createElement("option");
    o.value = String(idx);
    o.textContent = p.name;
    sel.appendChild(o);
  }});
}}

function applyPreset() {{
  const presets = getPresets();
  const idx = parseInt(document.getElementById("presetSelect")?.value || "0", 10);
  const p = presets[idx];
  if (!p) return;

  document.querySelector('.tab[data-tab="convert"]').click();

  document.getElementById("basename").value = p.basename || "";
  document.getElementById("text").value = p.text || "";
  document.getElementById("lengthScale").value = p.lengthScale || "";

  document.getElementById("pauseBetweenLines").value = p.pauseBetweenLines || "300";
  document.getElementById("mp3Quality").value = p.mp3Quality || "3";
  document.getElementById("volumePct").value = p.volumePct || "100";
  document.getElementById("pitchPct").value = p.pitchPct || "100";

  setStatus("good","Preset applied: " + p.name);
  refreshTools();
}}

function savePreset() {{
  const name = (document.getElementById("presetName")?.value || "").trim();
  if (!name) {{
    setStatus("bad","Preset name is empty.");
    return;
  }}

  const p = {{
    name: name,
    basename: document.getElementById("basename")?.value || "",
    lengthScale: document.getElementById("lengthScale")?.value || "",
    mp3Quality: document.getElementById("mp3Quality")?.value || "3",
    volumePct: document.getElementById("volumePct")?.value || "100",
    pitchPct: document.getElementById("pitchPct")?.value || "100",
    pauseBetweenLines: document.getElementById("pauseBetweenLines")?.value || "300",
    text: document.getElementById("text")?.value || ""
  }};

  const presets = getPresets();
  const existing = presets.findIndex(x => x.name === name);
  if (existing >= 0) presets[existing] = p;
  else presets.unshift(p);

  savePresets(presets);
  refreshPresetSelect();
  setStatus("good","Preset saved: " + name);
}}

function deletePreset() {{
  const presets = getPresets();
  const idx = parseInt(document.getElementById("presetSelect").value || "0", 10);
  const p = presets[idx];
  if (!p) return;

  presets.splice(idx, 1);
  savePresets(presets);
  refreshPresetSelect();
  setStatus("good","Preset deleted: " + p.name);
}}

function getHistory() {{
  const raw = localStorage.getItem(LS_KEYS.history);
  if (!raw) return [];
  try {{
    const h = JSON.parse(raw);
    return Array.isArray(h) ? h : [];
  }} catch {{
    return [];
  }}
}}

function saveHistory(items) {{
  localStorage.setItem(LS_KEYS.history, JSON.stringify(items));
}}

function pushHistory(item) {{
  const h = getHistory();
  h.unshift(item);
  if (h.length > 50) h.length = 50;
  saveHistory(h);
}}

function clearHistory() {{
  localStorage.removeItem(LS_KEYS.history);
  refreshHistory();
  setStatus("good","History cleared.");
}}

function refreshHistory() {{
  const h = getHistory();
  const box = document.getElementById("historyList");
  box.innerHTML = "";
  if (h.length === 0) {{
    box.innerHTML = '<div class="small">No history yet. Convert something first.</div>';
    return;
  }}
  h.forEach((it, idx) => {{
    const dt = new Date(it.ts);
    const div = document.createElement("div");
    div.className = "hitem";
    div.innerHTML = `
      <div class="meta">
        <div class="left">
          <code>${{dt.toLocaleString()}}</code>
          <code>${{it.model}}</code>
          <code>${{it.filename}}</code>
        </div>
        <div class="left">
          <button class="secondary" onclick="historyLoad(${{idx}})">Load</button>
          <button class="secondary" onclick="historyCopyName(${{idx}})">Copy name</button>
        </div>
      </div>
      <div class="small mono">${{escapeHtml(it.textPreview || "")}}</div>
    `;
    box.appendChild(div);
  }});
}}

function escapeHtml(s) {{
  return String(s)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;");
}}

function historyLoad(idx) {{
  const h = getHistory();
  const it = h[idx];
  if (!it) return;

  document.querySelector('.tab[data-tab="convert"]').click();
  const voiceSel = document.getElementById("voice");
  if (voiceSel && [...voiceSel.options].some(o => o.value === it.model)) {{
    voiceSel.value = it.model;
  }}
    document.getElementById("basename").value = it.basename || "";
  document.getElementById("text").value = it.textPreview || "";
  document.getElementById("lengthScale").value =
    it.length_scale ? String(it.length_scale) : "";

  document.getElementById("pauseBetweenLines").value =
    (it.pause_between_lines_ms != null) ? String(it.pause_between_lines_ms) : "300";

  document.getElementById("mp3Quality").value =
    (it.mp3_quality != null) ? String(it.mp3_quality) : "3";

  document.getElementById("volumePct").value =
    (it.volume_pct != null) ? String(it.volume_pct) : "100";

  document.getElementById("pitchPct").value =
    (it.pitch_pct != null) ? String(it.pitch_pct) : "100";


  setStatus("good","Loaded from history.");
  refreshTools();
}}

function historyCopyName(idx) {{
  const h = getHistory();
  const it = h[idx];
  if (!it) return;
  copy(it.filename);
}}

function init() {{
  tabsInit();
  restoreApiKey();
  refreshPresetSelect();
  refreshHistory();
  refreshTools();
  setStatus("idle","Ready. Paste API key, load voices.");
}}
init();
</script>
</body>
</html>
"""

@app.get("/", response_class=HTMLResponse)
def ui():
    return UI_HTML

