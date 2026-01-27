# TTS Lite (Piper)

Self-hosted text-to-speech (TTS) with a simple web UI (ttsmaker-style),
backed by Piper + FFmpeg (MP3 output).

Designed for a single-user homelab: TLS is terminated at a reverse proxy
(HAProxy), and the container listens only on localhost.

> This project is built to demonstrate production-style DevOps practices
> (Docker, CI, secure configuration, staged environments) in a homelab setting.

## Security

This project is designed for single-user/self-hosted deployments.

**Do not expose the container directly to the internet.**
- Terminate TLS at a reverse proxy (HAProxy/Nginx/Caddy) and bind the app to localhost.
- Use an API key (`X-API-Key`) and keep it in `.env` or secret manager (never commit secrets).
- Consider IP allowlisting at the reverse proxy (LAN-only access).
- Consider rate limiting to prevent abuse.
- Output files may contain sensitive content—store them on trusted storage only.

### Secrets hygiene

This project follows a layered security approach appropriate for a single-user,
self-hosted environment, while documenting a clear path toward production-grade
hardening.

- Runtime secrets (API keys, URLs) are provided via environment variables
  (`.env`) and are never committed to Git.
- `.env.example` documents required variables without containing real secrets.
- CI/CD pipelines should inject secrets using GitHub Environments, not files.
- The `TTS_API_KEY` should be treated as a bearer token and rotated periodically.

#### Browser considerations
- The web UI stores the API key in browser localStorage for convenience.
- This is acceptable for a trusted, single-user workstation.
- Do **not** use the UI on shared or untrusted computers.
- Clearing browser storage immediately invalidates stored credentials on that device.

#### Network controls
- The application is designed to run behind a reverse proxy (HAProxy/Nginx).
- The container should bind only to `127.0.0.1` and never be directly exposed.
- IP allowlisting and rate limiting at the proxy layer are strongly recommended.

#### Planned security upgrades
The following mechanisms are intentionally out of scope for the initial release,
but are documented as future enhancements:

- Short-lived, signed download URLs instead of header-based authorization
- Mutual TLS (mTLS) for non-browser automation clients
- Rate limiting and request quotas at the reverse proxy
- Certificate revocation (CRL/OCSP) for client authentication

## Features
- Web UI: paste text → choose voice → convert → preview → download MP3
- API key auth via `X-API-Key`
- Model directory mounted read-only (NFS/TrueNAS)
- Output MP3 written to mounted storage
- FastAPI backend + static UI served from the same container
- Presets and history stored locally in the browser (no server-side user state)

### Phase 2 (v0.3.x)
- Tagged multi-voice ES/EN using explicit tags (`[en]...[/en]`, `[es]...[/es]`)
- Per-language voice selection (EN / ES) in tagged mode
- Independent SRT export (single + batch):
  - `lines` mode for normal multiline text
  - `segments` mode for tagged multi-voice
- Estimated total audio length display (durations + pauses)
- Batch generation with optional SRT per item
- Debug option to keep intermediate WAVs (tagged mode)

## Architecture
- Browser → `https://tts-lite.vladram.com` (HAProxy TLS)
- HAProxy → container `localhost:8080` (HTTP)
- Container → NFS-mounted storage for voices + output

## Requirements
- Docker + Docker Compose
- Piper voices (`.onnx`) placed in your voices directory (not included in repo)
- FFmpeg is inside the container (installed via Dockerfile)

## Upgrade notes (v0.3.x)

### Required config files
Phase 2 features (tagged multi-voice + SRT) require these files to exist
inside the container:

- `configs/voices.json`
- `configs/mixing.json`

They are copied into the image at build time.

If these files are missing:
- Normal (single-voice) mode still works
- Tagged mode requests will return an actionable error explaining the fix

### Docker / CI note
The Docker image must be built from the **repo root** so `configs/` is included.

Example:
```bash
docker build -f api/Dockerfile .

## Quick start (VM)

> Note:
> - Piper voice models (`.onnx`) are not included and must be provided separately.
> - Phase 2 tagged mode relies on `configs/voices.json` to map languages to models.

1) Clone repo
```bash
git clone <YOUR_REPO_URL>
cd tts-lite
