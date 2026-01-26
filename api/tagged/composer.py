"""
Composer for tagged multi-voice rendering.
Handles parsing, TTS generation, normalization/validation, concatenation, and encoding.
"""
import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .parser import Segment, TagParseError, parse_tagged_text
from .srt import Cue, build_cues, serialize_srt


def get_audio_info(wav_path: Path) -> Tuple[int, int]:
    """
    Get sample rate and channels from WAV file using ffprobe.
    
    Args:
        wav_path: Path to WAV file
    
    Returns:
        Tuple of (sample_rate, channels)
    
    Raises:
        HTTPException: If ffprobe fails or cannot read audio info
    """
    from fastapi import HTTPException
    import subprocess
    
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
        from fastapi import HTTPException
        raise HTTPException(
            status_code=500,
            detail=f"ffprobe failed to read audio info: {str(e)}"
        )

def get_audio_duration_ms(wav_path: Path) -> int:
    """
    Get audio duration in milliseconds using ffprobe.
    
    Args:
        wav_path: Path to WAV file
    
    Returns:
        Duration in milliseconds
    """
    import subprocess
    from fastapi import HTTPException
    
    try:
        cmd = [
            "ffprobe", "-v", "error",
            "-select_streams", "a:0",
            "-show_entries", "stream=duration",
            "-of", "json",
            str(wav_path)
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        data = json.loads(result.stdout)
        duration_sec = float(data["streams"][0].get("duration", 0))
        return int(duration_sec * 1000)
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"ffprobe failed to get duration: {str(e)}"
        )


def render_tagged_to_mp3_and_srt(
    text: str,
    voices_config: Dict,
    mixing_config: Dict,
    voices_dir: Path,
    tmp_dir: Path,
    out_dir: Path,
    basename: str,
    length_scale: Optional[float],
    volume_pct: int,
    pitch_pct: int,
    pause_ms_switch_lang: int,
    pause_ms_sentence_end: int,
    normalize_audio: bool,
    debug_keep_wavs: bool,
    piper_to_wav_func,
    normalize_wav_func,
    make_silence_wav_func,
    concat_wavs_func,
    run_func,
    tagged_voice_map: Optional[Dict[str, str]] = None,
    make_srt: bool = False,
) -> Dict:
    """
    Render tagged text to MP3 and optionally SRT.
    
    Args:
        text: Tagged text input
        voices_config: Config from configs/voices.json
        mixing_config: Config from configs/mixing.json
        voices_dir: Directory with .onnx models
        tmp_dir: Temporary directory for WAV files
        out_dir: Output directory for MP3/SRT
        basename: Base filename (without extension)
        length_scale: Speech speed (0.5-2.0)
        volume_pct: Volume percentage (10-300)
        pitch_pct: Pitch percentage (50-150)
        pause_ms_switch_lang: Pause on language switch (160-220)
        pause_ms_sentence_end: Pause at sentence end (300-400)
        normalize_audio: Whether to normalize segments
        debug_keep_wavs: Whether to keep temporary WAVs
        piper_to_wav_func: Function to call Piper
        normalize_wav_func: Function to normalize WAV
        make_silence_wav_func: Function to create silence WAV
        concat_wavs_func: Function to concatenate WAVs
        run_func: Function to run external commands
    
    Returns:
        Dict with filename(s), download_url(s), and optional zip info
    """
    from fastapi import HTTPException
    
    # Use tagged_voice_map if provided, otherwise fallback to voices_config
    if tagged_voice_map:
        # Validate tagged_voice_map has required keys
        required_keys = {"en", "es"}
        missing_keys = required_keys - set(tagged_voice_map.keys())
        if missing_keys:
            raise HTTPException(
                status_code=400,
                detail=f"tagged_voice_map missing required key: '{missing_keys.pop()}'"
            )
        # Validate tagged_voice_map models
        for lang, model_name in tagged_voice_map.items():
            if not model_name.endswith(".onnx"):
                raise HTTPException(
                    status_code=400,
                    detail=f"tagged_voice_map model for '{lang}' must end with .onnx: {model_name}"
                )
            model_path = (voices_dir / model_name).resolve()
            if not str(model_path).startswith(str(voices_dir.resolve())):
                raise HTTPException(
                    status_code=400,
                    detail=f"tagged_voice_map invalid path for '{lang}': {model_name}"
                )
            if not model_path.exists():
                raise HTTPException(
                    status_code=404,
                    detail=f"tagged_voice_map model not found for '{lang}': {model_name}"
                )
        voice_map = tagged_voice_map
        supported_langs = list(tagged_voice_map.keys())
        default_lang = voices_config.get("default_lang", "en")
    else:
        voice_map = voices_config["langs"]
        supported_langs = list(voices_config["langs"].keys())
        default_lang = voices_config["default_lang"]
    
    try:
        segments = parse_tagged_text(text, supported_langs)
    except TagParseError as e:
        raise HTTPException(status_code=400, detail=f"Invalid tags: {str(e)}")
    
    if not segments:
        raise HTTPException(status_code=400, detail="No segments found after parsing")
    
    # Assign default_lang to segments without lang (text outside tags)
    for seg in segments:
        if not seg.lang:
            seg.lang = default_lang
    
    # Get sentence end regex
    sentence_end_regex = re.compile(mixing_config.get("sentence_end_regex", r"[.!?…]$"))
    
    # Generate WAVs for each segment
    segment_wavs: List[Path] = []
    segment_durations_ms: List[int] = []
    pauses_ms: List[int] = []
    tmp_created: List[Path] = []
    
    # Setup debug directory if debug_keep_wavs is enabled
    debug_dir = None
    if debug_keep_wavs:
        debug_dir = tmp_dir / "debug" / basename
        debug_dir.mkdir(parents=True, exist_ok=True)
    
    try:
        for i, seg in enumerate(segments):
            # Get model for this language (use voice_map which may be from tagged_voice_map or config)
            model_name = voice_map.get(seg.lang)
            if not model_name:
                raise HTTPException(
                    status_code=400,
                    detail=f"No voice model configured for language '{seg.lang}'. Check configs/voices.json or tagged_voice_map."
                )
            
            model_path = (voices_dir / model_name).resolve()
            if not model_path.exists():
                raise HTTPException(
                    status_code=404,
                    detail=f"Voice model not found for '{seg.lang}': {model_name}"
                )
            
            # Generate WAV - use debug_dir if enabled, otherwise tmp_dir
            wav_base_dir = debug_dir if debug_dir else tmp_dir
            raw_wav = wav_base_dir / f"{basename}_seg_{i:03d}.raw.wav"
            final_wav = wav_base_dir / f"{basename}_seg_{i:03d}.wav"
            
            piper_to_wav_func(model_path, seg.text, raw_wav, length_scale)
            # Only track for cleanup if NOT in debug mode
            if not debug_keep_wavs:
                tmp_created.append(raw_wav)
            
            # Normalize or validate
            if normalize_audio:
                normalize_wav_func(raw_wav, final_wav)
                if not debug_keep_wavs:
                    tmp_created.append(final_wav)
            else:
                # Validate format matches target
                sr, ch = get_audio_info(raw_wav)
                target_sr = mixing_config["targets"]["sample_rate"]
                target_ch = mixing_config["targets"]["channels"]
                if sr != target_sr or ch != target_ch:
                    raise HTTPException(
                        status_code=400,
                        detail=f"Segment {i+1} has sample_rate={sr}, channels={ch}, but target is {target_sr}Hz/{target_ch}ch. Enable 'Normalize audio' to fix this."
                    )
                # Use raw WAV as-is
                final_wav = raw_wav
            
            segment_wavs.append(final_wav)
            
            # Get duration
            duration_ms = get_audio_duration_ms(final_wav)
            segment_durations_ms.append(duration_ms)
            
            # Calculate pause after this segment (if not last)
            if i < len(segments) - 1:
                next_seg = segments[i + 1]
                same_lang = (seg.lang == next_seg.lang)
                
                if same_lang:
                    base_pause = mixing_config["pauses_ms"]["same_lang"]
                else:
                    base_pause = pause_ms_switch_lang
                
                # Check if segment ends with sentence
                seg_text_stripped = seg.text.strip()
                ends_sentence = bool(sentence_end_regex.search(seg_text_stripped))
                
                if ends_sentence:
                    pause_ms = max(base_pause, pause_ms_sentence_end)
                else:
                    pause_ms = base_pause
                
                pauses_ms.append(pause_ms)
        
        # Build parts list: segment WAVs + silence WAVs
        parts: List[Path] = []
        wav_base_dir = debug_dir if debug_dir else tmp_dir
        for i, seg_wav in enumerate(segment_wavs):
            parts.append(seg_wav)
            if i < len(pauses_ms):
                sil_wav = wav_base_dir / f"{basename}_sil_{i:03d}.wav"
                make_silence_wav_func(sil_wav, pauses_ms[i])
                if not debug_keep_wavs:
                    tmp_created.append(sil_wav)
                parts.append(sil_wav)
        
        # Concatenate to final WAV (use debug_dir if debug mode, otherwise tmp_dir)
        final_wav_path = wav_base_dir / f"{basename}.wav"
        concat_wavs_func(parts, final_wav_path)
        if not debug_keep_wavs:
            tmp_created.append(final_wav_path)
        
        # Encode MP3 (CBR 192k for tagged mode)
        mp3_path = out_dir / f"{basename}.mp3"
        bitrate_kbps = mixing_config.get("tagged_mp3_bitrate_kbps", 192)
        
        # Build filters (volume and pitch)
        filters = []
        if volume_pct != 100:
            filters.append(f"volume={volume_pct/100.0:.3f}")
        
        if pitch_pct != 100:
            pitch = pitch_pct / 100.0
            tempo = 1.0 / pitch
            target_sr = mixing_config["targets"]["sample_rate"]
            
            if tempo < 0.5 or tempo > 2.0:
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
                f"asetrate={target_sr}*{pitch:.6f},aresample={target_sr},{atempo_chain}"
            )
        
        ffmpeg_cmd = ["ffmpeg", "-y", "-i", str(final_wav_path)]
        if filters:
            ffmpeg_cmd += ["-filter:a", ",".join(filters)]
        ffmpeg_cmd += ["-codec:a", "libmp3lame", "-b:a", f"{bitrate_kbps}k", str(mp3_path)]
        
        run_func(ffmpeg_cmd, err_label="ffmpeg(mp3)")
        
        # Generate SRT if requested
        srt_path = None
        if make_srt:
            # Build segment dicts for SRT
            seg_dicts = [{"text": seg.text, "lang": seg.lang} for seg in segments]
            cues = build_cues(seg_dicts, segment_durations_ms, pauses_ms)
            srt_content = serialize_srt(cues)
            
            srt_path = out_dir / f"{basename}.srt"
            srt_path.write_text(srt_content, encoding="utf-8")
        
        # Calculate estimated total duration: sum of all segment durations + all pauses
        estimated_duration_ms = sum(segment_durations_ms) + sum(pauses_ms)
        
        result = {
            "mp3_path": mp3_path,
            "tmp_created": tmp_created if debug_keep_wavs else [],
            "segments": [{"text": seg.text, "lang": seg.lang} for seg in segments],
            "durations_ms": segment_durations_ms,
            "pauses_ms": pauses_ms,
            "estimated_duration_ms": estimated_duration_ms
        }
        
        if srt_path:
            result["srt_path"] = srt_path
        
        return result
        
    except Exception as e:
        # Cleanup on error (unless debug mode)
        # Safety: only delete files within tmp_dir, never OUT_DIR artifacts
        if not debug_keep_wavs:
            tmp_dir_resolved = tmp_dir.resolve()
            for p in tmp_created:
                try:
                    p_resolved = p.resolve()
                    # Only unlink if path is within tmp_dir
                    if str(p_resolved).startswith(str(tmp_dir_resolved)):
                        p.unlink(missing_ok=True)
                except:
                    pass
        raise
