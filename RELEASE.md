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
