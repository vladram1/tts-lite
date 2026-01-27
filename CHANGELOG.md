# Changelog

All notable changes to this project will be documented in this file.

This project follows Semantic Versioning: `MAJOR.MINOR.PATCH`.

## [0.3.1] - 2026-01-26
### Fixed
- CI: Docker build context updated to build from repo root so Phase 2 configs and modules are included
- No runtime or API changes from v0.3.0

## [0.3.0] - 2026-01-26
### Added
- Phase 2: Tagged multi-voice mode (ES/EN) with explicit tags `[en]...[/en]` and `[es]...[/es]` (no autodetect, no nesting)
- Language voice selection via `tagged_voice_map` (per-request), with fallback to `configs/voices.json`
- Independent SRT export for both single and batch:
  - `srt_mode="lines"` for normal multiline (aligned to per-line timing + pauses)
  - `srt_mode="segments"` for tagged mode (aligned to segments + inserted pauses)
- New SRT download endpoint: `/downloadsrt/{filename}`
- UI: Tagged mode toggle with per-language voice selectors (EN/ES)
- UI: Export SRT available in both Convert and Batch (independent from tagged mode)
- UI: Estimated total length display (based on segment/line durations + pauses)
- UI: Batch tagged mode controls and per-item “Download SRT” buttons when SRT is generated
- Presets: save/restore selected voice model + tagged settings + SRT settings (and debug flag)

### Changed
- Tagged mode MP3 encoding defaults to CBR (bitrate from `configs/mixing.json`, default 192k) without affecting normal mode VBR workflow
- Improved validation:
  - `srt_mode` validated and constrained by `tagged_mode` (prevents invalid combinations)
  - Tag parsing errors return clear 400s for malformed/mismatched/unsupported tags

### Debug
- Tagged mode debug option `debug_keep_wavs`:
  - keeps intermediate WAVs under `TMP_DIR/debug/<basename>/`
  - cleanup guarded to only delete files under TMP_DIR (never OUT_DIR)

### Security / Ops
- Actionable errors when Phase 2 configs are missing, including expected paths and fix guidance
- Docker build updated to include new modules/configs needed for Phase 2 (tagged + SRT)

## [0.2.0] - 2026-01-25
### Added
- Batch generation endpoint (`/batch`) with sync + async job mode and status polling (`/batch/status/{job_id}`)
- Multiline pause support (`pause_between_lines_ms`) using per-line WAV + exact silence + WAV concat, then single MP3 encode
- Audio controls: MP3 VBR quality (`mp3_quality`), volume (`volume_pct`), pitch (`pitch_pct`)
- Web UI tabs: Convert / Batch / Presets / History / Tools
- Presets and history stored in browser localStorage; history restores all audio params

### Security
- API key protection via `X-API-Key` (single-user design)
- Voices directory mounted read-only recommended

