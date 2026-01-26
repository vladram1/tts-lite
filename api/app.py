# Required imports for the API
import os  # For environment variable access
import re  # For regular expressions (filename validation)
import subprocess  # For executing external commands (piper and ffmpeg)
import time
import zipfile
import uuid  # For generating unique IDs for files
import json  # For loading config files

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

# =========================
# Phase 2 Config Loading
# =========================

# Load Phase 2 configs (tagged multi-voice)
CONFIGS_DIR = Path(__file__).parent.parent / "configs"
VOICES_CONFIG: Optional[Dict] = None
MIXING_CONFIG: Optional[Dict] = None

def load_phase2_configs():
    """Load voices.json and mixing.json configs. Called at startup."""
    global VOICES_CONFIG, MIXING_CONFIG
    voices_path = CONFIGS_DIR / "voices.json"
    mixing_path = CONFIGS_DIR / "mixing.json"
    
    if voices_path.exists():
        try:
            VOICES_CONFIG = json.loads(voices_path.read_text(encoding="utf-8"))
        except Exception as e:
            print(f"Warning: Failed to load voices.json: {e}")
            VOICES_CONFIG = None
    else:
        VOICES_CONFIG = None
    
    if mixing_path.exists():
        try:
            MIXING_CONFIG = json.loads(mixing_path.read_text(encoding="utf-8"))
        except Exception as e:
            print(f"Warning: Failed to load mixing.json: {e}")
            MIXING_CONFIG = None
    else:
        MIXING_CONFIG = None

# Load configs at module import
load_phase2_configs()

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

def _get_audio_info(wav_path: Path) -> tuple[int, int]:
    """
    Get sample rate and channels from WAV file using ffprobe.
    
    Returns:
        Tuple of (sample_rate, channels)
    """
    try:
        cmd = [
            "ffprobe", "-v", "error",
            "-select_streams", "a:0",
            "-show_entries", "stream=sample_rate,channels",
            "-of", "json",
            str(wav_path)
        ]
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=True
        )
        data = json.loads(result.stdout)
        stream = data.get("streams", [{}])[0]
        sr = int(stream.get("sample_rate", 0))
        ch = int(stream.get("channels", 0))
        if sr == 0 or ch == 0:
            raise ValueError("Invalid audio stream info")
        return (sr, ch)
    except (subprocess.CalledProcessError, json.JSONDecodeError, ValueError, KeyError, IndexError) as e:
        raise HTTPException(
            status_code=500,
            detail=f"ffprobe failed to read audio info: {str(e)}"
        )

def _get_audio_duration_ms(wav_path: Path) -> int:
    """
    Get audio duration in milliseconds using ffprobe.
    
    Returns:
        Duration in milliseconds
    """
    try:
        cmd = [
            "ffprobe", "-v", "error",
            "-select_streams", "a:0",
            "-show_entries", "stream=duration",
            "-of", "json",
            str(wav_path)
        ]
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=True
        )
        data = json.loads(result.stdout)
        duration_sec = float(data["streams"][0].get("duration", 0))
        return int(duration_sec * 1000)
    except (subprocess.CalledProcessError, json.JSONDecodeError, ValueError, KeyError, IndexError) as e:
        raise HTTPException(
            status_code=500,
            detail=f"ffprobe failed to get duration: {str(e)}"
        )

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
    # Phase 2: Tagged multi-voice fields
    tagged_mode: Optional[bool] = Field(False, description="Enable tagged multi-voice mode")
    make_srt: Optional[bool] = Field(False, description="Generate SRT subtitle file")
    srt_mode: Optional[str] = Field("auto", description="SRT generation mode: auto, lines, segments")
    tagged_voice_map: Optional[Dict[str, str]] = Field(None, description="Voice model mapping per language: {'en': 'model.onnx', 'es': 'model.onnx'}")
    normalize_audio: Optional[bool] = Field(True, description="Normalize audio segments before concatenation")
    pause_ms_switch_lang: Optional[int] = Field(180, ge=160, le=220, description="Pause on language switch (ms)")
    pause_ms_sentence_end: Optional[int] = Field(350, ge=300, le=400, description="Pause at sentence end (ms)")
    debug_keep_wavs: Optional[bool] = Field(False, description="Keep temporary WAV files for debugging")

class BatchItem(BaseModel):
    text: str = Field(..., min_length=1, max_length=8000)

class BatchParams(BaseModel):
    pause_between_lines_ms: Optional[int] = Field(None, ge=0, le=800)
    length_scale: Optional[float] = Field(None, ge=0.5, le=2.0)
    mp3_quality: Optional[int] = Field(None, ge=0, le=9)
    volume_pct: Optional[int] = Field(None, ge=10, le=300)
    pitch_pct: Optional[int] = Field(None, ge=50, le=150)
    # Phase 2: Tagged multi-voice fields
    tagged_mode: Optional[bool] = Field(False, description="Enable tagged multi-voice mode")
    srt_mode: Optional[str] = Field("auto", description="SRT generation mode: auto, lines, segments")
    tagged_voice_map: Optional[Dict[str, str]] = Field(None, description="Voice model mapping per language: {'en': 'model.onnx', 'es': 'model.onnx'}")
    normalize_audio: Optional[bool] = Field(True, description="Normalize audio segments before concatenation")
    pause_ms_switch_lang: Optional[int] = Field(180, ge=160, le=220, description="Pause on language switch (ms)")
    pause_ms_sentence_end: Optional[int] = Field(350, ge=300, le=400, description="Pause at sentence end (ms)")
    debug_keep_wavs: Optional[bool] = Field(False, description="Keep temporary WAV files for debugging")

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
    srt_filename: Optional[str] = None
    srt_download_url: Optional[str] = None
    estimated_duration_ms: Optional[int] = None
    estimated_duration_sec: Optional[float] = None

class BatchResponse(BaseModel):
    job_id: Optional[str] = None
    status: str
    results: List[BatchFileResult] = []
    zip_filename: Optional[str] = None
    zip_download_url: Optional[str] = None  

# =========================
# API Endpoints
# =========================

def _run_one_tts_like_request(model: str, text: str, basename: str, params: Optional[BatchParams], make_srt: bool = False) -> Dict[str, str]:
    req = TTSRequest(
        model=model,
        text=text,
        basename=basename,
        length_scale=(params.length_scale if params else None),
        pause_between_lines_ms=(params.pause_between_lines_ms if params else None),
        mp3_quality=(params.mp3_quality if params else None),
        volume_pct=(params.volume_pct if params else None),
        pitch_pct=(params.pitch_pct if params else None),
        tagged_mode=(params.tagged_mode if params else False),
        make_srt=make_srt,
        srt_mode=(params.srt_mode if params else "auto"),
        tagged_voice_map=(params.tagged_voice_map if params else None),
        normalize_audio=(params.normalize_audio if params else True),
        pause_ms_switch_lang=(params.pause_ms_switch_lang if params else 180),
        pause_ms_sentence_end=(params.pause_ms_sentence_end if params else 350),
        debug_keep_wavs=(params.debug_keep_wavs if params else False),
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
    # Phase 2: Validate srt_mode
    if req.srt_mode:
        allowed_modes = {"auto", "lines", "segments"}
        if req.srt_mode not in allowed_modes:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid srt_mode. Allowed: auto, lines, segments."
            )
        # Enforce mode compatibility
        if not req.tagged_mode and req.srt_mode == "segments":
            raise HTTPException(
                status_code=400,
                detail="srt_mode='segments' is only valid when tagged_mode=true. Use 'lines' or 'auto'."
            )
        if req.tagged_mode and req.srt_mode == "lines":
            # Tagged mode does not support lines mode (only segments)
            raise HTTPException(
                status_code=400,
                detail="srt_mode='lines' is not supported in tagged mode. Use 'segments' or 'auto'."
            )
    
    # Phase 2: Check if tagged mode is enabled
    if req.tagged_mode:
        return _tts_core_tagged(req)
    
    # Normal mode: existing behavior (unchanged)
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

        # Calculate estimated duration (before cleanup)
        estimated_duration_ms = 0
        if pause_ms > 0 and multiline:
            # Line-based: sum segment durations + pauses
            for i, line in enumerate(lines):
                line_stripped = line.strip()
                is_last = (i == len(lines) - 1)
                
                if line_stripped:
                    seg_wav = TMP_DIR / f"{base}_seg_{i:03d}.wav"
                    if seg_wav.exists():
                        estimated_duration_ms += _get_audio_duration_ms(seg_wav)
                
                # Add pause after this line (if not last)
                if not is_last and pause_ms > 0:
                    estimated_duration_ms += pause_ms
        else:
            # Single-line or no pause: use final WAV duration
            estimated_duration_ms = _get_audio_duration_ms(wav_path)

        # Generate SRT if requested (normal mode)
        srt_filename = None
        srt_download_url = None
        if req.make_srt:
            srt_mode = req.srt_mode or "auto"
            # Determine if we should use line-based SRT
            # "lines" mode: always use line-based if multiline or pause_ms > 0
            # "auto" mode: use line-based if multiline or pause_ms > 0
            # "segments" mode: not applicable in normal mode, fallback to simple
            use_line_based = False
            if srt_mode == "lines":
                use_line_based = (multiline or pause_ms > 0)
            elif srt_mode == "auto":
                use_line_based = (multiline or pause_ms > 0)
            # else srt_mode == "segments": not applicable, will use simple mode
            
            # Line-based SRT: requires multiline text and pause_ms > 0
            if use_line_based and multiline and pause_ms > 0:
                # Line-based SRT: use the same segments we generated for audio
                import sys
                from pathlib import Path
                tagged_path = Path(__file__).parent / "tagged"
                if str(tagged_path.parent) not in sys.path:
                    sys.path.insert(0, str(tagged_path.parent))
                from tagged.srt import Cue, format_srt_time, serialize_srt
                
                cues: List[Cue] = []
                current_time_ms = 0
                
                for i, line in enumerate(lines):
                    line_stripped = line.strip()
                    is_last = (i == len(lines) - 1)
                    
                    if line_stripped:
                        # Get duration of this segment's normalized WAV
                        seg_wav = TMP_DIR / f"{base}_seg_{i:03d}.wav"
                        if seg_wav.exists():
                            duration_ms = _get_audio_duration_ms(seg_wav)
                            start_ms = current_time_ms
                            end_ms = start_ms + duration_ms
                            
                            cues.append(Cue(
                                index=len(cues) + 1,
                                start_time_ms=start_ms,
                                end_time_ms=end_ms,
                                text=line_stripped
                            ))
                            
                            current_time_ms = end_ms
                            
                            # Add pause after this segment (if not last)
                            if not is_last and pause_ms > 0:
                                current_time_ms += pause_ms
                    else:
                        # Empty line: still add pause if not last
                        if not is_last and pause_ms > 0:
                            current_time_ms += pause_ms
                
                if cues:
                    srt_content = serialize_srt(cues)
                    srt_path = OUT_DIR / f"{base}.srt"
                    srt_path.write_text(srt_content, encoding="utf-8")
                    srt_filename = srt_path.name
                    srt_download_url = f"{PUBLIC_BASE_URL}/downloadsrt/{srt_filename}"
            else:
                # Single-line or simple mode: one cue for entire audio
                import sys
                from pathlib import Path
                tagged_path = Path(__file__).parent / "tagged"
                if str(tagged_path.parent) not in sys.path:
                    sys.path.insert(0, str(tagged_path.parent))
                from tagged.srt import Cue, format_srt_time, serialize_srt
                
                duration_ms = _get_audio_duration_ms(wav_path)
                cues = [Cue(
                    index=1,
                    start_time_ms=0,
                    end_time_ms=duration_ms,
                    text=req.text.strip()
                )]
                
                srt_content = serialize_srt(cues)
                srt_path = OUT_DIR / f"{base}.srt"
                srt_path.write_text(srt_content, encoding="utf-8")
                srt_filename = srt_path.name
                srt_download_url = f"{PUBLIC_BASE_URL}/downloadsrt/{srt_filename}"

    finally:
        # Clean up temporary files (intermediate WAVs)
        for p in tmp_created:
            p.unlink(missing_ok=True)

    filename = mp3_path.name
    result = {
        "basename": base,
        "filename": filename,
        "download_url": f"{PUBLIC_BASE_URL}/download/{filename}",
        "model": req.model,
        "estimated_duration_ms": estimated_duration_ms,
        "estimated_duration_sec": round(estimated_duration_ms / 1000.0, 1),
    }
    if srt_filename:
        result["srt_filename"] = srt_filename
        result["srt_download_url"] = srt_download_url
    return result

def _tts_core_tagged(req: TTSRequest) -> Dict[str, str]:
    """
    Tagged multi-voice mode handler.
    """
    # Check configs are loaded
    if VOICES_CONFIG is None or MIXING_CONFIG is None:
        raise HTTPException(
            status_code=500,
            detail="Phase2 configs missing: expected /app/configs/voices.json and /app/configs/mixing.json. Fix Docker build context (compose build.context=.) or mount ./configs -> /app/configs."
        )
    
    # Generate base filename
    base = req.basename or f"tts_{uuid.uuid4().hex[:10]}"
    base = SAFE_NAME.sub("_", base).strip("_")
    
    # Import tagged composer
    import sys
    from pathlib import Path
    tagged_path = Path(__file__).parent / "tagged"
    if str(tagged_path) not in sys.path:
        sys.path.insert(0, str(tagged_path.parent))
    from tagged.composer import render_tagged_to_mp3_and_srt
    
    # Render tagged text
    vol_pct = int(req.volume_pct if req.volume_pct is not None else 100)
    pitch_pct = int(req.pitch_pct if req.pitch_pct is not None else 100)
    
    result = render_tagged_to_mp3_and_srt(
        text=req.text,
        voices_config=VOICES_CONFIG,
        mixing_config=MIXING_CONFIG,
        voices_dir=PIPER_VOICES_DIR,
        tmp_dir=TMP_DIR,
        out_dir=OUT_DIR,
        basename=base,
        length_scale=req.length_scale,
        volume_pct=vol_pct,
        pitch_pct=pitch_pct,
        pause_ms_switch_lang=int(req.pause_ms_switch_lang or 180),
        pause_ms_sentence_end=int(req.pause_ms_sentence_end or 350),
        normalize_audio=bool(req.normalize_audio if req.normalize_audio is not None else True),
        debug_keep_wavs=bool(req.debug_keep_wavs or False),
        piper_to_wav_func=_piper_to_wav,
        normalize_wav_func=_normalize_wav,
        make_silence_wav_func=_make_silence_wav,
        concat_wavs_func=_concat_wavs,
        run_func=_run,
        tagged_voice_map=req.tagged_voice_map,
        make_srt=bool(req.make_srt or False),
    )
    
    mp3_path = result["mp3_path"]
    srt_path = result["srt_path"]
    
    # Cleanup temp files unless debug mode
    if not req.debug_keep_wavs:
        for p in result.get("tmp_created", []):
            try:
                p.unlink(missing_ok=True)
            except:
                pass
    
    # Build response
    estimated_duration_ms = result.get("estimated_duration_ms", 0)
    response = {
        "basename": base,
        "filename": mp3_path.name,
        "download_url": f"{PUBLIC_BASE_URL}/download/{mp3_path.name}",
        "model": "tagged_multi_voice",
        "estimated_duration_ms": estimated_duration_ms,
        "estimated_duration_sec": round(estimated_duration_ms / 1000.0, 1),
    }
    
    # Add SRT info if generated
    if req.make_srt and "srt_path" in result:
        srt_path = result["srt_path"]
        response["srt_filename"] = srt_path.name
        response["srt_download_url"] = f"{PUBLIC_BASE_URL}/downloadsrt/{srt_path.name}"
    
    return response

def _batch_worker(job_id: str, req: BatchRequest):
    try:
        BATCH_JOBS[job_id]["status"] = "running"
        results: List[Dict[str, str]] = []

        prefix = SAFE_NAME.sub("_", (req.basename_prefix or "batch")).strip("_") or "batch"

        for i, item in enumerate(req.items, start=1):
            base = f"{prefix}_{i:03d}"
            out = _run_one_tts_like_request(req.model, item.text, base, req.params, make_srt=req.make_srt)
            result_item = {
                "basename": out["basename"],
                "filename": out["filename"],
                "download_url": out["download_url"],
            }
            # Phase 2: Include SRT filename and URL if present (independent of tagged mode)
            if "srt_filename" in out:
                result_item["srt_filename"] = out["srt_filename"]
            if "srt_download_url" in out:
                result_item["srt_download_url"] = out["srt_download_url"]
            # Include estimated duration if present
            if "estimated_duration_ms" in out:
                result_item["estimated_duration_ms"] = out["estimated_duration_ms"]
            if "estimated_duration_sec" in out:
                result_item["estimated_duration_sec"] = out["estimated_duration_sec"]
            results.append(result_item)

        zip_filename = None
        zip_url = None

        if req.make_zip:
            zip_filename = f"{prefix}_{job_id[:8]}.zip"
            zip_path = OUT_DIR / zip_filename
            with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as z:
                for r in results:
                    # Add MP3
                    z.write(OUT_DIR / r["filename"], arcname=r["filename"])
                    # Add SRT if present (tagged mode with make_srt)
                    if "srt_filename" in r:
                        srt_path = OUT_DIR / r["srt_filename"]
                        if srt_path.exists():
                            z.write(srt_path, arcname=r["srt_filename"])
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

@app.get("/downloadsrt/{filename}")
def download_srt(filename: str, x_api_key: Optional[str] = Header(default=None)):
    require_api_key(x_api_key)

    # Basic validation: do not allow slashes in the name and must end with .srt
    if "/" in filename or "\\" in filename or not filename.endswith(".srt"):
        raise HTTPException(status_code=400, detail="Invalid filename")

    target = (OUT_DIR / filename).resolve()
    if not str(target).startswith(str(OUT_DIR.resolve())):
        raise HTTPException(status_code=400, detail="Invalid filename")
    if not target.exists():
        raise HTTPException(status_code=404, detail="File not found")

    return FileResponse(path=target, media_type="application/x-subrip", filename=filename)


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
      --bad: #ff3a3a;          /* Error/negative color (bad status badges, danger buttons) */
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

        <!-- Export SRT controls (always visible, independent of tagged mode) -->
        <div style="margin-top:10px; padding:12px; border:1px solid var(--border); border-radius:12px; background:rgba(64,192,87,0.05);">
          <label style="display:flex; gap:8px; align-items:center; margin-bottom:10px;">
            <input id="makeSrt" type="checkbox" style="width:auto" onchange="toggleSrtMode()" />
            <span><b>Export SRT</b></span>
          </label>
          
          <div id="srtModeControls" style="display:none; margin-top:10px;">
            <div class="row">
              <div class="col">
                <label>SRT mode</label>
                <select id="srtMode">
                  <option value="auto" selected>auto (default)</option>
                  <option value="lines">lines</option>
                  <option value="segments" id="srtModeSegments">segments</option>
                </select>
                <div class="small" id="srtModeHelper" style="margin-top:4px; color:var(--muted);"></div>
              </div>
            </div>
          </div>
        </div>

        <!-- Phase 2: Tagged multi-voice controls -->
        <div style="margin-top:10px; padding:12px; border:1px solid var(--border); border-radius:12px; background:rgba(122,162,255,0.05);">
          <label style="display:flex; gap:8px; align-items:center; margin-bottom:10px;">
            <input id="taggedMode" type="checkbox" style="width:auto" onchange="toggleTaggedMode()" />
            <span><b>Tagged multi-voice</b></span>
          </label>
          
          <div id="taggedControls" style="display:none; margin-top:10px;">
            <div class="row">
              <div class="col">
                <label>EN voice model</label>
                <select id="taggedEnVoice"></select>
              </div>
              <div class="col">
                <label>ES voice model</label>
                <select id="taggedEsVoice"></select>
              </div>
            </div>
            
            <div class="row" style="margin-top:10px">
              <div class="col">
                <label>Current language</label>
                <select id="currentLang">
                  <option value="en">EN</option>
                  <option value="es">ES</option>
                </select>
              </div>
              <div class="col">
                <label>&nbsp;</label>
                <button class="secondary" onclick="insertTagBlock()" style="width:100%">Insert block</button>
              </div>
            </div>
            
            <div class="row" style="margin-top:10px">
              <div class="col">
                <label style="display:flex; gap:8px; align-items:center">
                  <input id="normalizeAudio" type="checkbox" checked style="width:auto" />
                  Normalize audio
                </label>
              </div>
              <div class="col">
                <label style="display:flex; gap:8px; align-items:center">
                  <input id="debugKeepWavs" type="checkbox" style="width:auto" />
                  Debug: keep WAVs
                </label>
              </div>
            </div>
            
            <div class="row" style="margin-top:10px">
              <div class="col">
                <label>Pause on language switch (ms)</label>
                <select id="pauseSwitchLang">
                  <option value="160">160</option>
                  <option value="180" selected>180 (default)</option>
                  <option value="200">200</option>
                  <option value="220">220</option>
                </select>
              </div>
              <div class="col">
                <label>Sentence-end pause (ms)</label>
                <select id="pauseSentenceEnd">
                  <option value="300">300</option>
                  <option value="350" selected>350 (default)</option>
                  <option value="400">400</option>
                </select>
              </div>
            </div>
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
                  <button class="secondary" onclick="downloadLast()" id="btnDownloadLast">Download MP3</button>
                  <button class="secondary" onclick="downloadLastSrt()" id="btnDownloadSrt" style="display:none">Download SRT</button>
                  <button class="secondary" onclick="copyLastLink()">Copy download URL</button>
                </div>
                <div class="footnote" id="downloadNote">
                  Download is fetched with the API key header (URL alone won’t work without auth).
                </div>
              </div>
            </div>
          </div>
        </div>

        <!-- Batch tab: Process multiple texts at once -->
        <div id="tab-batch" style="display:none">
          <!-- Voice model indicator (from Convert tab) -->
          <div style="margin-bottom:10px; padding:8px; border:1px solid var(--border); border-radius:8px; background:rgba(255,255,255,0.02);">
            <span class="small">Voice model (from Convert): <span id="batchVoiceIndicator" style="font-weight:600; color:var(--text);">Not selected</span></span>
          </div>
          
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

          <!-- Export SRT controls for batch (always visible) -->
          <div style="margin-top:10px; padding:12px; border:1px solid var(--border); border-radius:12px; background:rgba(64,192,87,0.05);">
            <label style="display:flex; gap:8px; align-items:center; margin-bottom:10px;">
              <input id="batchMakeSrt" type="checkbox" style="width:auto" onchange="toggleBatchSrtMode()" />
              <span><b>Export SRT</b></span>
            </label>
            
            <div id="batchSrtModeControls" style="display:none; margin-top:10px;">
              <div class="row">
                <div class="col">
                  <label>SRT mode</label>
                  <select id="batchSrtMode">
                    <option value="auto" selected>auto (default)</option>
                    <option value="lines">lines</option>
                    <option value="segments" id="batchSrtModeSegments">segments</option>
                  </select>
                  <div class="small" id="batchSrtModeHelper" style="margin-top:4px; color:var(--muted);"></div>
                </div>
              </div>
            </div>
          </div>

          <!-- Phase 2: Tagged multi-voice controls for batch -->
          <div style="margin-top:10px; padding:12px; border:1px solid var(--border); border-radius:12px; background:rgba(122,162,255,0.05);">
            <label style="display:flex; gap:8px; align-items:center; margin-bottom:10px;">
              <input id="batchTaggedMode" type="checkbox" style="width:auto" onchange="toggleBatchTaggedMode()" />
              <span><b>Tagged multi-voice</b></span>
            </label>
            
            <div id="batchTaggedControls" style="display:none; margin-top:10px;">
              <div class="row">
                <div class="col">
                  <label>EN voice model</label>
                  <select id="batchTaggedEnVoice"></select>
                </div>
                <div class="col">
                  <label>ES voice model</label>
                  <select id="batchTaggedEsVoice"></select>
                </div>
              </div>
              
              <div class="row" style="margin-top:10px">
                <div class="col">
                  <label>Current language</label>
                  <select id="batchCurrentLang">
                    <option value="en">EN</option>
                    <option value="es">ES</option>
                  </select>
                </div>
                <div class="col">
                  <label>&nbsp;</label>
                  <button class="secondary" onclick="insertBatchTagBlock()" style="width:100%">Insert block</button>
                </div>
              </div>
              
              <div class="row" style="margin-top:10px">
                <div class="col">
                  <label style="display:flex; gap:8px; align-items:center">
                    <input id="batchNormalizeAudio" type="checkbox" checked style="width:auto" />
                    Normalize audio
                  </label>
                </div>
                <div class="col">
                  <label style="display:flex; gap:8px; align-items:center">
                    <input id="batchDebugKeepWavs" type="checkbox" style="width:auto" />
                    Debug: keep WAVs
                  </label>
                </div>
              </div>
              
              <div class="row" style="margin-top:10px">
                <div class="col">
                  <label>Pause on language switch (ms)</label>
                  <select id="batchPauseSwitchLang">
                    <option value="160">160</option>
                    <option value="180" selected>180 (default)</option>
                    <option value="200">200</option>
                    <option value="220">220</option>
                  </select>
                </div>
                <div class="col">
                  <label>Sentence-end pause (ms)</label>
                  <select id="batchPauseSentenceEnd">
                    <option value="300">300</option>
                    <option value="350" selected>350 (default)</option>
                    <option value="400">400</option>
                  </select>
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
// Lazy-loaded DOM elements for estimated duration display
let estimatedDurationEl = null;
let estimatedDurationValueEl = null;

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

// Helper function to get player element safely
function getPlayerEl() {{
  return document.getElementById("player");
}}

function setStatus(kind, msg) {{
  const badge = document.getElementById("statusBadge");
  const text = document.getElementById("statusText");
  if (!badge || !text) return;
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
        const tabEl = document.getElementById("tab-" + n);
        if (tabEl) tabEl.style.display = (n === name) ? "block" : "none";
      }});
      if (name === "history") refreshHistory();
      if (name === "tools") refreshTools();
      // Sync SRT mode UI when switching tabs
      if (name === "convert") syncSrtModeConvert();
      if (name === "batch") syncSrtModeBatch();
    }});
  }});
}}

// Get API key from input field
function getApiKey() {{
  const apiKeyEl = document.getElementById("apiKey");
  return apiKeyEl ? apiKeyEl.value : "";
}}

function persistApiKey() {{
  const k = getApiKey();
  if (k) localStorage.setItem(LS_KEYS.apiKey, k);
}}

// Restore API key from localStorage on page load
function restoreApiKey() {{
  const k = localStorage.getItem(LS_KEYS.apiKey);
  if (k) {{
    const apiKeyEl = document.getElementById("apiKey");
    if (apiKeyEl) apiKeyEl.value = k;
  }}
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
  if (sel) {{
    sel.innerHTML = "";
    data.voices.forEach(v => {{
      const o = document.createElement("option");
      o.value = v;
      o.textContent = v;
      sel.appendChild(o);
    }});
    // Update batch voice indicator when voice is selected
    updateBatchVoiceIndicator();
  }}
  
  // Populate tagged voice dropdowns (EN and ES)
  const taggedEnVoice = document.getElementById("taggedEnVoice");
  const taggedEsVoice = document.getElementById("taggedEsVoice");
  const batchTaggedEnVoice = document.getElementById("batchTaggedEnVoice");
  const batchTaggedEsVoice = document.getElementById("batchTaggedEsVoice");
  
  [taggedEnVoice, taggedEsVoice, batchTaggedEnVoice, batchTaggedEsVoice].forEach(sel => {{
    if (sel) {{
      sel.innerHTML = "";
      data.voices.forEach(v => {{
        const o = document.createElement("option");
        o.value = v;
        o.textContent = v;
        sel.appendChild(o);
      }});
    }}
  }});
  
  setStatus("good", "Voices loaded: " + data.voices.length);
  updateBatchVoiceIndicator();
  refreshTools();
}}

// Clear all form fields and reset to defaults
function clearText() {{
  const textEl = document.getElementById("text");
  if (textEl) textEl.value = "";
  const basenameEl = document.getElementById("basename");
  if (basenameEl) basenameEl.value = "";
  const lengthScaleEl = document.getElementById("lengthScale");
  if (lengthScaleEl) lengthScaleEl.value = "";
  const pauseBetweenLinesEl = document.getElementById("pauseBetweenLines");
  if (pauseBetweenLinesEl) pauseBetweenLinesEl.value = "300";
  const mp3QualityEl = document.getElementById("mp3Quality");
  if (mp3QualityEl) mp3QualityEl.value = "3";
  const volumePctEl = document.getElementById("volumePct");
  if (volumePctEl) volumePctEl.value = "100";
  const pitchPctEl = document.getElementById("pitchPct");
  if (pitchPctEl) pitchPctEl.value = "100";
  
  // Phase 2: Reset SRT fields
  const makeSrtEl = document.getElementById("makeSrt");
  if (makeSrtEl) {{
    makeSrtEl.checked = false;
    toggleSrtMode();
  }}
  
  // Phase 2: Reset tagged mode fields
  const taggedModeEl = document.getElementById("taggedMode");
  if (taggedModeEl) {{
    taggedModeEl.checked = false;
    toggleTaggedMode();
  }}
  
  // Reset debug keep WAVs
  const debugKeepWavsEl = document.getElementById("debugKeepWavs");
  if (debugKeepWavsEl) debugKeepWavsEl.checked = false;

  setStatus("idle","Cleared.");
  syncSrtModeConvert();
  refreshTools();
}}


function currentPayload() {{
  const voiceEl = document.getElementById("voice");
  const model = voiceEl ? voiceEl.value || "" : "";
  const textEl = document.getElementById("text");
  const text = textEl ? textEl.value || "" : "";
  const basenameEl = document.getElementById("basename");
  const basename = basenameEl ? basenameEl.value || null : null;

  const lengthScaleEl = document.getElementById("lengthScale");
  const lengthScaleRaw = lengthScaleEl ? lengthScaleEl.value : "";
  const pauseEl = document.getElementById("pauseBetweenLines");
  const pauseRaw = pauseEl ? pauseEl.value : "";
  const volumeEl = document.getElementById("volumePct");
  const volumeRaw = volumeEl ? volumeEl.value : "";
  const pitchEl = document.getElementById("pitchPct");
  const pitchRaw = pitchEl ? pitchEl.value : "";

  const payload = {{
    model: model,
    text: text,
    basename: basename
  }};

  if (lengthScaleRaw) payload.length_scale = parseFloat(lengthScaleRaw);

  // Always send pause_between_lines_ms as an int (0/200/300/500/800)
  // Backward compatible: server ignores it if not implemented; your server now supports it.
  payload.pause_between_lines_ms = parseInt(pauseRaw || "0", 10);
  const mp3QualityEl = document.getElementById("mp3Quality");
  const mp3QualityRaw = mp3QualityEl ? mp3QualityEl.value : "3";
  payload.mp3_quality = parseInt(mp3QualityRaw || "3", 10);
  payload.volume_pct = parseInt(volumeRaw || "100", 10);
  payload.pitch_pct = parseInt(pitchRaw || "100", 10);

  // Phase 2: SRT fields (always available, independent of tagged mode)
  const makeSrtEl = document.getElementById("makeSrt");
  if (makeSrtEl) {{
    payload.make_srt = makeSrtEl.checked;
    if (payload.make_srt) {{
      const srtModeEl = document.getElementById("srtMode");
      if (srtModeEl) {{
        let srtMode = srtModeEl.value || "auto";
        // Ensure valid combination: if tagged_mode is false, never send "segments"
        const taggedModeEl = document.getElementById("taggedMode");
        const taggedMode = taggedModeEl ? taggedModeEl.checked : false;
        if (!taggedMode && srtMode === "segments") {{
          srtMode = "lines";
        }}
        // If tagged_mode is true, never send "lines" (not supported)
        if (taggedMode && srtMode === "lines") {{
          srtMode = "auto";
        }}
        payload.srt_mode = srtMode;
      }}
    }}
  }}
  
  // Phase 2: Tagged multi-voice fields
  const taggedModeEl = document.getElementById("taggedMode");
  if (taggedModeEl) {{
    payload.tagged_mode = taggedModeEl.checked;
    if (payload.tagged_mode) {{
      payload.normalize_audio = (() => {{
        const el = document.getElementById("normalizeAudio");
        return el ? el.checked !== false : true;
      }})();
      payload.pause_ms_switch_lang = parseInt((() => {{
        const el = document.getElementById("pauseSwitchLang");
        return el ? el.value || "180" : "180";
      }})(), 10);
      payload.pause_ms_sentence_end = parseInt((() => {{
        const el = document.getElementById("pauseSentenceEnd");
        return el ? el.value || "350" : "350";
      }})(), 10);
      payload.debug_keep_wavs = (() => {{
        const el = document.getElementById("debugKeepWavs");
        return el ? el.checked : false;
      }})();
      
      // Build tagged_voice_map from EN/ES dropdowns
      const taggedEnVoiceEl = document.getElementById("taggedEnVoice");
      const taggedEsVoiceEl = document.getElementById("taggedEsVoice");
      if (taggedEnVoiceEl && taggedEsVoiceEl) {{
        const enVoice = taggedEnVoiceEl.value;
        const esVoice = taggedEsVoiceEl.value;
        if (enVoice && esVoice) {{
          payload.tagged_voice_map = {{ "en": enVoice, "es": esVoice }};
        }}
      }}
    }}
  }}

  return payload;
}}

// Phase 2: Sync SRT mode UI based on tagged mode state (Convert tab)
function syncSrtModeConvert() {{
  const taggedModeEl = document.getElementById("taggedMode");
  const srtModeEl = document.getElementById("srtMode");
  const segmentsOption = document.getElementById("srtModeSegments");
  const linesOption = srtModeEl ? [...srtModeEl.options].find(o => o.value === "lines") : null;
  const helperEl = document.getElementById("srtModeHelper");
  
  if (!srtModeEl) return;
  
  const taggedMode = taggedModeEl ? taggedModeEl.checked : false;
  
  if (segmentsOption) {{
    if (taggedMode) {{
      segmentsOption.disabled = false;
      segmentsOption.style.display = "";
    }} else {{
      segmentsOption.disabled = true;
      segmentsOption.style.display = "none";
      // If segments is selected, switch to "lines"
      if (srtModeEl.value === "segments") {{
        srtModeEl.value = "lines";
      }}
    }}
  }}
  
  // Disable "lines" option when tagged mode is ON (not supported)
  if (linesOption) {{
    if (taggedMode) {{
      linesOption.disabled = true;
      // If lines is selected, switch to "auto"
      if (srtModeEl.value === "lines") {{
        srtModeEl.value = "auto";
      }}
    }} else {{
      linesOption.disabled = false;
    }}
  }}
  
  if (helperEl) {{
    if (taggedMode) {{
      helperEl.textContent = "lines = per line breaks, segments = per tagged block";
    }} else {{
      helperEl.textContent = "Segments = tagged only";
    }}
  }}
}}

// Phase 2: Toggle SRT mode controls visibility
function toggleSrtMode() {{
  const makeSrtEl = document.getElementById("makeSrt");
  if (!makeSrtEl) return;
  const checked = makeSrtEl.checked;
  const controls = document.getElementById("srtModeControls");
  if (controls) controls.style.display = checked ? "block" : "none";
  if (checked) syncSrtModeConvert();
  refreshTools();
}}

// Phase 2: Sync SRT mode UI based on tagged mode state (Batch tab)
function syncSrtModeBatch() {{
  const batchTaggedModeEl = document.getElementById("batchTaggedMode");
  const batchSrtModeEl = document.getElementById("batchSrtMode");
  const segmentsOption = document.getElementById("batchSrtModeSegments");
  const linesOption = batchSrtModeEl ? [...batchSrtModeEl.options].find(o => o.value === "lines") : null;
  const helperEl = document.getElementById("batchSrtModeHelper");
  
  if (!batchSrtModeEl) return;
  
  const batchTaggedMode = batchTaggedModeEl ? batchTaggedModeEl.checked : false;
  
  if (segmentsOption) {{
    if (batchTaggedMode) {{
      segmentsOption.disabled = false;
      segmentsOption.style.display = "";
    }} else {{
      segmentsOption.disabled = true;
      segmentsOption.style.display = "none";
      // If segments is selected, switch to "lines"
      if (batchSrtModeEl.value === "segments") {{
        batchSrtModeEl.value = "lines";
      }}
    }}
  }}
  
  // Disable "lines" option when batch tagged mode is ON (not supported)
  if (linesOption) {{
    if (batchTaggedMode) {{
      linesOption.disabled = true;
      // If lines is selected, switch to "auto"
      if (batchSrtModeEl.value === "lines") {{
        batchSrtModeEl.value = "auto";
      }}
    }} else {{
      linesOption.disabled = false;
    }}
  }}
  
  if (helperEl) {{
    if (batchTaggedMode) {{
      helperEl.textContent = "lines = per line breaks, segments = per tagged block";
    }} else {{
      helperEl.textContent = "Segments = tagged only";
    }}
  }}
}}

// Phase 2: Toggle batch SRT mode controls visibility
function toggleBatchSrtMode() {{
  const batchMakeSrtEl = document.getElementById("batchMakeSrt");
  if (!batchMakeSrtEl) return;
  const checked = batchMakeSrtEl.checked;
  const controls = document.getElementById("batchSrtModeControls");
  if (controls) controls.style.display = checked ? "block" : "none";
  if (checked) syncSrtModeBatch();
}}

// Phase 2: Toggle tagged mode controls visibility
function toggleTaggedMode() {{
  const taggedModeEl = document.getElementById("taggedMode");
  if (!taggedModeEl) return;
  const checked = taggedModeEl.checked;
  const controls = document.getElementById("taggedControls");
  if (controls) controls.style.display = checked ? "block" : "none";
  
  // Show/hide debug checkbox
  const debugKeepWavsEl = document.getElementById("debugKeepWavs");
  if (debugKeepWavsEl) {{
    debugKeepWavsEl.closest(".col").style.display = checked ? "block" : "none";
  }}
  
  // Sync SRT mode UI
  syncSrtModeConvert();
  refreshTools();
}}

// Phase 2: Toggle batch tagged mode controls visibility
function toggleBatchTaggedMode() {{
  const batchTaggedModeEl = document.getElementById("batchTaggedMode");
  if (!batchTaggedModeEl) return;
  const checked = batchTaggedModeEl.checked;
  const controls = document.getElementById("batchTaggedControls");
  if (controls) controls.style.display = checked ? "block" : "none";
  
  // Show/hide debug checkbox
  const batchDebugKeepWavsEl = document.getElementById("batchDebugKeepWavs");
  if (batchDebugKeepWavsEl) {{
    batchDebugKeepWavsEl.closest(".col").style.display = checked ? "block" : "none";
  }}
  
  // Sync SRT mode UI
  syncSrtModeBatch();
}}

// Phase 2: Insert language tag block at cursor position
function insertTagBlock() {{
  const textarea = document.getElementById("text");
  const lang = document.getElementById("currentLang")?.value || "en";
  const cursorPos = textarea.selectionStart;
  const textBefore = textarea.value.substring(0, cursorPos);
  const textAfter = textarea.value.substring(cursorPos);
  
  const block = `[${{lang}}]\n\n[/${{lang}}]`;
  textarea.value = textBefore + block + textAfter;
  
  // Place cursor inside the block
  const newPos = cursorPos + `[${{lang}}]\n`.length;
  textarea.setSelectionRange(newPos, newPos);
  textarea.focus();
  
  refreshTools();
}}

// Phase 2: Insert language tag block at cursor position in Batch textarea
function insertBatchTagBlock() {{
  const textarea = document.getElementById("batchText");
  if (!textarea) return;
  
  const batchCurrentLangEl = document.getElementById("batchCurrentLang");
  const lang = batchCurrentLangEl ? (batchCurrentLangEl.value || "en") : "en";
  
  // Get cursor position (fallback to end if not supported)
  let cursorPos = textarea.value.length;
  if (typeof textarea.selectionStart === "number") {{
    cursorPos = textarea.selectionStart;
  }}
  
  const textBefore = textarea.value.substring(0, cursorPos);
  const textAfter = textarea.value.substring(cursorPos);
  
  const block = `[${{lang}}]\n\n[/${{lang}}]`;
  textarea.value = textBefore + block + textAfter;
  
  // Place cursor inside the block (on the blank line between tags)
  if (typeof textarea.setSelectionRange === "function") {{
    const newPos = cursorPos + `[${{lang}}]\n`.length;
    textarea.setSelectionRange(newPos, newPos);
  }}
  textarea.focus();
}}

// Update batch voice indicator from Convert tab voice selector
function updateBatchVoiceIndicator() {{
  const voiceEl = document.getElementById("voice");
  const indicatorEl = document.getElementById("batchVoiceIndicator");
  if (!indicatorEl) return;
  
  if (voiceEl && voiceEl.value) {{
    indicatorEl.textContent = voiceEl.value;
  }} else {{
    indicatorEl.textContent = "Not selected";
  }}
}}

// Update Tools tab with current payload JSON and curl command
// Called when form values change
function refreshTools() {{
  const payload = currentPayload();
  const payloadBox = document.getElementById("payloadBox");
  if (payloadBox) payloadBox.textContent = JSON.stringify(payload, null, 2);

  const curl = [
    'curl -s "' + BASE + '/tts" \\\\',
    '  -H "Content-Type: application/json" \\\\',
    '  -H "X-API-Key: $TTS_API_KEY" \\\\',
    "  -d '" + JSON.stringify(payload).replace(/'/g, "'\\''") + "'"
  ].join("\\n");
  const curlBox = document.getElementById("curlBox");
  if (curlBox) curlBox.textContent = curl;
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

  const btnConvert = document.getElementById("btnConvert");
  if (btnConvert) btnConvert.disabled = true;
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
    const btnConvert = document.getElementById("btnConvert");
    if (btnConvert) btnConvert.disabled = false;
    return;
  }}

  const data = await r.json();
  lastResult = data;

  // Get player element once for reuse throughout this function
  const player = getPlayerEl();

  // Show/hide SRT download button based on response
  const btnDownloadSrt = document.getElementById("btnDownloadSrt");
  if (btnDownloadSrt) {{
    if (data.srt_filename && data.srt_download_url) {{
      btnDownloadSrt.style.display = "block";
    }} else {{
      btnDownloadSrt.style.display = "none";
    }}
  }}

  // Show estimated duration if available
  if (!estimatedDurationEl) {{
    estimatedDurationEl = document.getElementById("estimatedDuration");
  }}
  if (!estimatedDurationValueEl) {{
    estimatedDurationValueEl = document.getElementById("estimatedDurationValue");
  }}
  if (estimatedDurationEl && estimatedDurationValueEl) {{
    if (data.estimated_duration_ms || data.estimated_duration_sec) {{
      const durationSec = data.estimated_duration_sec || (data.estimated_duration_ms ? (data.estimated_duration_ms / 1000.0) : 0);
      estimatedDurationValueEl.textContent = durationSec.toFixed(1);
      estimatedDurationEl.style.display = "block";
    }} else {{
      estimatedDurationEl.style.display = "none";
    }}
  }}

  // Phase 2: Handle ZIP response (tagged mode + make_srt - legacy behavior, optional)
  if (data.zip_filename && data.zip_download_url) {{
    const zipResp = await fetch(data.zip_download_url.replace(BASE, ""), {{
      headers: {{ "X-API-Key": key }}
    }});
    if (!zipResp.ok) {{
      setStatus("bad","ZIP download fetch failed.");
      const btnConvert = document.getElementById("btnConvert");
      if (btnConvert) btnConvert.disabled = false;
      return;
    }}
    const zipBlob = await zipResp.blob();
    if (lastBlobUrl) URL.revokeObjectURL(lastBlobUrl);
    lastBlobUrl = URL.createObjectURL(zipBlob);
    
    // For ZIP, hide audio player and update download button
    if (player) player.style.display = "none";
    const btnDownload = document.getElementById("btnDownloadLast");
    if (btnDownload) btnDownload.textContent = "Download ZIP (MP3 + SRT)";
    const downloadNote = document.getElementById("downloadNote");
    if (downloadNote) downloadNote.textContent = "ZIP contains MP3 and SRT files. Download requires API key header.";
    
    setStatus("good","Done: " + data.zip_filename + " (contains MP3 + SRT)");
    const resultBox = document.getElementById("resultBox");
    if (resultBox) resultBox.style.display = "block";
    const btnConvert = document.getElementById("btnConvert");
    if (btnConvert) btnConvert.disabled = false;
    refreshTools();
    return;
  }}
  
  // Normal MP3: show audio player
  if (player) player.style.display = "block";
  const btnDownload = document.getElementById("btnDownloadLast");
  if (btnDownload) btnDownload.textContent = "Download MP3";
  const downloadNote = document.getElementById("downloadNote");
  if (downloadNote) downloadNote.textContent = "Download is fetched with the API key header (URL alone won't work without auth).";

  // Normal MP3 response
  const mp3Resp = await fetch("/download/" + data.filename, {{
    headers: {{ "X-API-Key": key }}
  }});
  if (!mp3Resp.ok) {{
    setStatus("bad","Download fetch failed.");
    const btnConvert = document.getElementById("btnConvert");
    if (btnConvert) btnConvert.disabled = false;
    return;
  }}

  const blob = await mp3Resp.blob();
  if (lastBlobUrl) URL.revokeObjectURL(lastBlobUrl);
  lastBlobUrl = URL.createObjectURL(blob);

  if (player) {{
    player.src = lastBlobUrl;
  }}

  const resultBox = document.getElementById("resultBox");
  if (resultBox) resultBox.style.display = "block";
  setStatus("good","Done: " + data.filename);

  // Show estimated duration if available
  if (!estimatedDurationEl) {{
    estimatedDurationEl = document.getElementById("estimatedDuration");
  }}
  if (!estimatedDurationValueEl) {{
    estimatedDurationValueEl = document.getElementById("estimatedDurationValue");
  }}
  if (estimatedDurationEl && estimatedDurationValueEl) {{
    if (data.estimated_duration_ms || data.estimated_duration_sec) {{
      const durationSec = data.estimated_duration_sec || (data.estimated_duration_ms ? (data.estimated_duration_ms / 1000.0) : 0);
      estimatedDurationValueEl.textContent = durationSec.toFixed(1);
      estimatedDurationEl.style.display = "block";
    }} else {{
      estimatedDurationEl.style.display = "none";
    }}
  }}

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
    pause_between_lines_ms: payload.pause_between_lines_ms || 0,
    estimated_duration_ms: data.estimated_duration_ms || null
  }});

  document.getElementById("btnConvert").disabled = false;
  refreshTools();
}}

function setBatchStatus(kind, msg) {{
  const badge = document.getElementById("batchStatusBadge");
  const text = document.getElementById("batchStatusText");
  if (!badge || !text) return;
  badge.className = "badge";
  if (kind === "good") badge.classList.add("good");
  if (kind === "bad") badge.classList.add("bad");
  badge.textContent = kind;
  text.textContent = msg;
}}

function clearBatch() {{
  const batchPrefixEl = document.getElementById("batchPrefix");
  if (batchPrefixEl) batchPrefixEl.value = "batch";
  const batchTextEl = document.getElementById("batchText");
  if (batchTextEl) batchTextEl.value = "";
  const batchZipEl = document.getElementById("batchZip");
  if (batchZipEl) batchZipEl.checked = true;
  const batchAsyncEl = document.getElementById("batchAsync");
  if (batchAsyncEl) batchAsyncEl.checked = false;
  // Phase 2: Reset batch tagged mode
  const batchTaggedEl = document.getElementById("batchTaggedMode");
  if (batchTaggedEl) {{
    batchTaggedEl.checked = false;
    toggleBatchTaggedMode();
  }}
  
  // Reset batch debug keep WAVs
  const batchDebugKeepWavsEl = document.getElementById("batchDebugKeepWavs");
  if (batchDebugKeepWavsEl) batchDebugKeepWavsEl.checked = false;
  
  const batchResultsEl = document.getElementById("batchResults");
  if (batchResultsEl) batchResultsEl.innerHTML = "";
  syncSrtModeBatch();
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
    const srtButton = r.srt_filename ? `<button class="secondary" onclick="batchDownloadSrt('${{r.srt_filename}}')">Download SRT</button>` : "";
    const estimatedText = (r.estimated_duration_ms || r.estimated_duration_sec) ? 
      `<div class="small" style="margin-top:4px;">Estimated: ${{(r.estimated_duration_sec || (r.estimated_duration_ms / 1000.0)).toFixed(1)}}s</div>` : "";
    div.innerHTML = `
      <div class="meta">
        <div class="left">
          <code>${{r.filename}}</code>
        </div>
        <div class="left">
          <button class="secondary" onclick="batchPreview('${{r.filename}}')">Play</button>
          <button class="secondary" onclick="batchDownload('${{r.filename}}')">Download MP3</button>
          ${{srtButton}}
        </div>
      </div>
      ${{estimatedText}}
      <audio id="aud_${{r.filename.replace(/[^a-zA-Z0-9]/g,'_')}}" controls style="width:100%"></audio>
    `;
    box.appendChild(div);
  }});
}}

async function batchDownloadSrt(filename) {{
  try {{
    const blob = await fetchBlobAuthed("/downloadsrt/" + filename);
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
    setBatchStatus("good", "SRT downloaded: " + filename);
  }} catch (e) {{
    setBatchStatus("bad", "SRT download failed: " + e);
  }}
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

  const voiceEl = document.getElementById("voice");
  const model = voiceEl ? voiceEl.value || "" : "";
  if (!model) {{ setBatchStatus("bad","Pick a voice model (Load voices first)."); return; }}

  const batchTextEl = document.getElementById("batchText");
  const blocks = parseBatchBlocks(batchTextEl ? batchTextEl.value || "" : "");
  if (blocks.length === 0) {{ setBatchStatus("bad","No blocks found."); return; }}

  // Phase 2: Get tagged mode settings for batch
  const batchTaggedModeEl = document.getElementById("batchTaggedMode");
  const batchTaggedMode = batchTaggedModeEl ? batchTaggedModeEl.checked : false;
  const batchMakeSrtEl = document.getElementById("batchMakeSrt");
  const batchMakeSrt = batchMakeSrtEl ? batchMakeSrtEl.checked : false;
  
  const batchPrefixEl = document.getElementById("batchPrefix");
  const pauseBetweenLinesEl = document.getElementById("pauseBetweenLines");
  const lengthScaleEl = document.getElementById("lengthScale");
  const mp3QualityEl = document.getElementById("mp3Quality");
  const volumePctEl = document.getElementById("volumePct");
  const pitchPctEl = document.getElementById("pitchPct");
  const batchSrtModeEl = document.getElementById("batchSrtMode");
  
  // Build tagged_voice_map for batch if tagged mode is enabled
  let batchTaggedVoiceMap = null;
  if (batchTaggedMode) {{
    const batchTaggedEnVoiceEl = document.getElementById("batchTaggedEnVoice");
    const batchTaggedEsVoiceEl = document.getElementById("batchTaggedEsVoice");
    if (batchTaggedEnVoiceEl && batchTaggedEsVoiceEl) {{
      const enVoice = batchTaggedEnVoiceEl.value;
      const esVoice = batchTaggedEsVoiceEl.value;
      if (enVoice && esVoice) {{
        batchTaggedVoiceMap = {{ "en": enVoice, "es": esVoice }};
      }}
    }}
  }}
  
  const payload = {{
    model: model,
    basename_prefix: (batchPrefixEl ? batchPrefixEl.value || "batch" : "batch"),
    items: blocks.map(t => ({{ text: t }})),
    params: {{
      pause_between_lines_ms: parseInt(pauseBetweenLinesEl ? pauseBetweenLinesEl.value || "300" : "300", 10),
      length_scale: (lengthScaleEl && lengthScaleEl.value ? parseFloat(lengthScaleEl.value) : null),
      mp3_quality: parseInt(mp3QualityEl ? mp3QualityEl.value || "3" : "3", 10),
      volume_pct: parseInt(volumePctEl ? volumePctEl.value || "100" : "100", 10),
      pitch_pct: parseInt(pitchPctEl ? pitchPctEl.value || "100" : "100", 10),
      // Phase 2: Tagged mode fields
      tagged_mode: batchTaggedMode,
      srt_mode: (() => {{
        if (!batchSrtModeEl) return "auto";
        let srtMode = batchSrtModeEl.value || "auto";
        // Ensure valid combination: if tagged_mode is false, never send "segments"
        if (!batchTaggedMode && srtMode === "segments") {{
          srtMode = "lines";
        }}
        // If tagged_mode is true, never send "lines" (not supported)
        if (batchTaggedMode && srtMode === "lines") {{
          srtMode = "auto";
        }}
        return srtMode;
      }})(),
      tagged_voice_map: batchTaggedVoiceMap,
      normalize_audio: (() => {{
        const el = document.getElementById("batchNormalizeAudio");
        return el ? el.checked !== false : true;
      }})(),
      pause_ms_switch_lang: (() => {{
        const el = document.getElementById("batchPauseSwitchLang");
        return parseInt(el ? el.value || "180" : "180", 10);
      }})(),
      pause_ms_sentence_end: (() => {{
        const el = document.getElementById("batchPauseSentenceEnd");
        return parseInt(el ? el.value || "350" : "350", 10);
      }})(),
      debug_keep_wavs: (() => {{
        const el = document.getElementById("batchDebugKeepWavs");
        return batchTaggedMode && el ? el.checked : false;
      }})()
    }},
    make_srt: batchMakeSrt,
    make_zip: (() => {{
      const el = document.getElementById("batchZip");
      return el ? el.checked : true;
    }})(),
    async_mode: (() => {{
      const el = document.getElementById("batchAsync");
      return el ? el.checked : false;
    }})()
  }};

  const btnBatch = document.getElementById("btnBatch");
  if (btnBatch) btnBatch.disabled = true;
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
    const btnBatch = document.getElementById("btnBatch");
    if (btnBatch) btnBatch.disabled = false;
  }}
}}

function downloadLast() {{
  if (!lastResult || !lastBlobUrl) return;
  // Phase 2: Handle ZIP download (tagged mode + make_srt)
  const filename = lastResult.zip_filename || lastResult.filename;
  const a = document.createElement("a");
  a.href = lastBlobUrl;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
}}

async function downloadLastSrt() {{
  if (!lastResult || !lastResult.srt_filename || !lastResult.srt_download_url) return;
  const key = getApiKey();
  if (!key) {{ setStatus("bad","Missing API key."); return; }}
  
  try {{
    const srtResp = await fetch(lastResult.srt_download_url.replace(BASE, ""), {{
      headers: {{ "X-API-Key": key }}
    }});
    if (!srtResp.ok) {{
      setStatus("bad","SRT download failed.");
      return;
    }}
    const blob = await srtResp.blob();
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = lastResult.srt_filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(a.href);
    setStatus("good","SRT downloaded: " + lastResult.srt_filename);
  }} catch (e) {{
    setStatus("bad","SRT download error: " + e);
  }}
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
  const payloadBox = document.getElementById("payloadBox");
  if (payloadBox) copy(payloadBox.textContent);
}}

function copyCurl() {{
  const curlBox = document.getElementById("curlBox");
  if (curlBox) copy(curlBox.textContent);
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

  const convertTab = document.querySelector('.tab[data-tab="convert"]');
  if (convertTab) convertTab.click();

  // Voice model (if available)
  if (p.voice) {{
    const voiceSel = document.getElementById("voice");
    if (voiceSel && [...voiceSel.options].some(o => o.value === p.voice)) {{
      voiceSel.value = p.voice;
    }}
  }}

  const basenameEl = document.getElementById("basename");
  if (basenameEl) basenameEl.value = p.basename || "";
  const textEl = document.getElementById("text");
  if (textEl) textEl.value = p.text || "";
  const lengthScaleEl = document.getElementById("lengthScale");
  if (lengthScaleEl) lengthScaleEl.value = p.lengthScale || "";

  const pauseBetweenLinesEl = document.getElementById("pauseBetweenLines");
  if (pauseBetweenLinesEl) pauseBetweenLinesEl.value = p.pauseBetweenLines || "300";
  const mp3QualityEl = document.getElementById("mp3Quality");
  if (mp3QualityEl) mp3QualityEl.value = p.mp3Quality || "3";
  const volumePctEl = document.getElementById("volumePct");
  if (volumePctEl) volumePctEl.value = p.volumePct || "100";
  const pitchPctEl = document.getElementById("pitchPct");
  if (pitchPctEl) pitchPctEl.value = p.pitchPct || "100";

  // Phase 2: SRT fields (always available)
  const makeSrtEl = document.getElementById("makeSrt");
  if (makeSrtEl && p.makeSrt !== undefined) {{
    makeSrtEl.checked = p.makeSrt;
    toggleSrtMode();
    if (p.makeSrt && p.srtMode) {{
      const srtModeEl = document.getElementById("srtMode");
      if (srtModeEl) srtModeEl.value = p.srtMode;
    }}
  }}
  
  // Phase 2: Tagged mode fields
  if (p.taggedMode !== undefined) {{
    const taggedModeEl = document.getElementById("taggedMode");
    if (taggedModeEl) {{
      taggedModeEl.checked = p.taggedMode;
      toggleTaggedMode();
      if (p.taggedMode) {{
        const normalizeAudioEl = document.getElementById("normalizeAudio");
        if (normalizeAudioEl && p.normalizeAudio !== undefined) normalizeAudioEl.checked = p.normalizeAudio;
        const pauseSwitchLangEl = document.getElementById("pauseSwitchLang");
        if (pauseSwitchLangEl && p.pauseSwitchLang) pauseSwitchLangEl.value = String(p.pauseSwitchLang);
        const pauseSentenceEndEl = document.getElementById("pauseSentenceEnd");
        if (pauseSentenceEndEl && p.pauseSentenceEnd) pauseSentenceEndEl.value = String(p.pauseSentenceEnd);
        
        // Restore debug keep WAVs
        const debugKeepWavsEl = document.getElementById("debugKeepWavs");
        if (debugKeepWavsEl && p.debugKeepWavs !== undefined) {{
          debugKeepWavsEl.checked = p.debugKeepWavs;
        }}
        
        // Restore tagged voice selections
        if (p.taggedEnVoice) {{
          const taggedEnVoiceEl = document.getElementById("taggedEnVoice");
          if (taggedEnVoiceEl) {{
            const options = [...taggedEnVoiceEl.options];
            if (options.some(o => o.value === p.taggedEnVoice)) {{
              taggedEnVoiceEl.value = p.taggedEnVoice;
            }}
          }}
        }}
        if (p.taggedEsVoice) {{
          const taggedEsVoiceEl = document.getElementById("taggedEsVoice");
          if (taggedEsVoiceEl) {{
            const options = [...taggedEsVoiceEl.options];
            if (options.some(o => o.value === p.taggedEsVoice)) {{
              taggedEsVoiceEl.value = p.taggedEsVoice;
            }}
          }}
        }}
      }}
    }}
  }}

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
    voice: document.getElementById("voice")?.value || "",
    basename: document.getElementById("basename")?.value || "",
    lengthScale: document.getElementById("lengthScale")?.value || "",
    mp3Quality: document.getElementById("mp3Quality")?.value || "3",
    volumePct: document.getElementById("volumePct")?.value || "100",
    pitchPct: document.getElementById("pitchPct")?.value || "100",
    pauseBetweenLines: document.getElementById("pauseBetweenLines")?.value || "300",
    text: document.getElementById("text")?.value || "",
    // Phase 2: SRT fields (always available)
    makeSrt: document.getElementById("makeSrt")?.checked || false,
    srtMode: (() => {{
      const el = document.getElementById("srtMode");
      return el ? el.value || "auto" : "auto";
    }})(),
    // Phase 2: Tagged mode fields
    taggedMode: document.getElementById("taggedMode")?.checked || false,
    taggedEnVoice: (() => {{
      const el = document.getElementById("taggedEnVoice");
      return el ? el.value || "" : "";
    }})(),
    taggedEsVoice: (() => {{
      const el = document.getElementById("taggedEsVoice");
      return el ? el.value || "" : "";
    }})(),
    normalizeAudio: document.getElementById("normalizeAudio")?.checked !== false,
    debugKeepWavs: (() => {{
      const el = document.getElementById("debugKeepWavs");
      return el ? el.checked : false;
    }})(),
    pauseSwitchLang: parseInt(document.getElementById("pauseSwitchLang")?.value || "180", 10),
    pauseSentenceEnd: parseInt(document.getElementById("pauseSentenceEnd")?.value || "350", 10)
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

  const convertTab = document.querySelector('.tab[data-tab="convert"]');
  if (convertTab) convertTab.click();
  const voiceSel = document.getElementById("voice");
  if (voiceSel && [...voiceSel.options].some(o => o.value === it.model)) {{
    voiceSel.value = it.model;
  }}
  const basenameEl = document.getElementById("basename");
  if (basenameEl) basenameEl.value = it.basename || "";
  const textEl = document.getElementById("text");
  if (textEl) textEl.value = it.textPreview || "";
  const lengthScaleEl = document.getElementById("lengthScale");
  if (lengthScaleEl) lengthScaleEl.value = it.length_scale ? String(it.length_scale) : "";

  const pauseBetweenLinesEl = document.getElementById("pauseBetweenLines");
  if (pauseBetweenLinesEl) pauseBetweenLinesEl.value =
    (it.pause_between_lines_ms != null) ? String(it.pause_between_lines_ms) : "300";

  const mp3QualityEl = document.getElementById("mp3Quality");
  if (mp3QualityEl) mp3QualityEl.value =
    (it.mp3_quality != null) ? String(it.mp3_quality) : "3";

  const volumePctEl = document.getElementById("volumePct");
  if (volumePctEl) volumePctEl.value =
    (it.volume_pct != null) ? String(it.volume_pct) : "100";

  const pitchPctEl = document.getElementById("pitchPct");
  if (pitchPctEl) pitchPctEl.value =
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
  try {{
    tabsInit();
    restoreApiKey();
    refreshPresetSelect();
    refreshHistory();
    refreshTools();
    setStatus("idle","Ready. Paste API key, load voices.");
    
    // Update batch voice indicator on init
    updateBatchVoiceIndicator();
    
    // Listen for voice selector changes to update batch indicator
    const voiceEl = document.getElementById("voice");
    if (voiceEl) {{
      voiceEl.addEventListener("change", updateBatchVoiceIndicator);
    }}
    
    // Sync SRT mode UI on init
    syncSrtModeConvert();
    syncSrtModeBatch();
    
    // Hide debug checkboxes initially (only show when tagged mode is ON)
    const debugKeepWavsEl = document.getElementById("debugKeepWavs");
    if (debugKeepWavsEl) {{
      debugKeepWavsEl.closest(".col").style.display = "none";
    }}
    const batchDebugKeepWavsEl = document.getElementById("batchDebugKeepWavs");
    if (batchDebugKeepWavsEl) {{
      batchDebugKeepWavsEl.closest(".col").style.display = "none";
    }}
  }} catch (e) {{
    console.error("UI init failed:", e);
    setStatus("bad","UI init failed: " + e);
  }}
}}
init();
</script>
</body>
</html>
"""

@app.get("/", response_class=HTMLResponse)
def ui():
    return UI_HTML

