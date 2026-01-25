# Changelog

All notable changes to this project will be documented in this file.

This project follows Semantic Versioning: `MAJOR.MINOR.PATCH`.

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

## Unreleased
- Initial public release

