# Release Process

This repo follows Semantic Versioning: `MAJOR.MINOR.PATCH`.

- **PATCH**: bug fixes, small internal improvements
- **MINOR**: new backward-compatible features (UI/API)
- **MAJOR**: breaking changes (API schema, auth changes, storage layout)

## Checklist

### 1) Prepare release branch
- [ ] Ensure `develop` is green (CI passing)
- [ ] Create `release/vX.Y.Z` from `develop`
- [ ] Update `CHANGELOG.md` (move items into the new version)
- [ ] Update `README.md` if behavior/flags changed
- [ ] Confirm release version matches Git tag (`vX.Y.Z`)

### 2) Stage validation
- [ ] Deploy to **stage**
- [ ] Validate:
  - [ ] UI loads
  - [ ] /health returns ok
  - [ ] /voices returns list (auth required)
  - [ ] /tts creates MP3
  - [ ] download works (auth required)
- [ ] Smoke test on Windows (PowerShell)

### 3) Promote to prod
- [ ] Merge `release/vX.Y.Z` → `main`
- [ ] Tag: `vX.Y.Z`
- [ ] Create GitHub Release with notes + changelog
- [ ] Deploy to **prod** (approval required)

### 4) Post-release
- [ ] Merge `main` back → `develop` (if needed)
- [ ] Rotate API key if required
- [ ] Confirm backups/retention for outputs

# Releases

## v0.3.1 — 2026-01-26
### What changed
- CI: Docker build now uses repo root context so Phase 2 configs/modules are included.

### Notes
- No runtime/API changes vs v0.3.0.
- Tag: `v0.3.1`

---

## v0.3.0 — 2026-01-26
### Highlights (Phase 2)
- Tagged multi-voice (ES/EN) using explicit tags `[en]...[/en]` and `[es]...[/es]` (no autodetect, no nesting).
- Independent SRT export for both single and batch.
- UI improvements:
  - Tagged mode toggle + per-language voice selectors (EN/ES)
  - Export SRT available in Convert + Batch
  - Estimated total length display (durations + pauses)
  - Presets save/restore voice + params

### API notes
- Normal mode:
  - `make_srt=true` supports `srt_mode="auto"` or `srt_mode="lines"`
- Tagged mode:
  - `tagged_mode=true` supports `srt_mode="auto"` or `srt_mode="segments"`
  - Optional `tagged_voice_map` (per-request) overrides config mapping.

### Debug
- `debug_keep_wavs=true` (tagged mode) keeps intermediates in `TMP_DIR/debug/<basename>/`.

Tag: `v0.3.0`

---

## v0.2.0 — 2026-01-25
### Highlights
- Batch generation with sync and async modes (`/batch`, `/batch/status/{job_id}`)
- Multiline pause support using per-line WAV + exact silence + single MP3 encode
- Audio controls:
  - MP3 VBR quality (`mp3_quality`)
  - Volume (`volume_pct`)
  - Pitch (`pitch_pct`)
- Web UI with tabs: Convert / Batch / Presets / History / Tools
- Presets and history stored in browser localStorage

### Technical notes
- Single-pass FFmpeg encoding after WAV concatenation
- Backward-compatible API changes only (no breaking changes)

### Security
- API key protection via `X-API-Key`
- Read-only voice model directory recommended

Tag: `v0.2.0`
