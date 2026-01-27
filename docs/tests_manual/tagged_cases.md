# Manual Test Cases for Tagged Multi-Voice Mode

## Test Case A: Valid Switch + Sentence End

**Input:**
```
[en]Hello world.[/en][es]Hola mundo.[/es]
```

**Expected:**
- 2 segments generated
- First segment: English "Hello world." (ends with sentence)
- Second segment: Spanish "Hola mundo." (ends with sentence)
- Pause between segments: max(switch_lang, sentence_end) = max(180, 350) = 350ms
- SRT should have 2 cues with proper timing including 350ms pause

---

## Test Case B: Outside Tags Uses Default Language

**Input:**
```
Some text [en]English text[/en] more text
```

**Expected:**
- 3 segments generated
- First segment: "Some text" → assigned to default_lang (from voices.json)
- Second segment: "English text" → English
- Third segment: "more text" → assigned to default_lang
- Pauses calculated based on language switches and sentence endings

---

## Test Case C: Nesting Triggers HTTP 400

**Input:**
```
[en]Text [es]Nested[/es][/en]
```

**Expected:**
- HTTP 400 error
- Error message indicating nested tags are not allowed (HTTP 400)

---

## Additional Test Cases

### Test Case D: Unclosed Tag

**Input:**
```
[en]Some text[/es]
```

**Expected:**
- HTTP 400 error
- Error message about mismatched tags: "[en] vs [/es]"

### Test Case E: Whitespace Outside Tags (Ignored)

**Input:**
```
   [en]Text[/en]   
```

**Expected:**
- 1 segment: "Text" in English
- Whitespace before/after tags is ignored (no segments created for whitespace-only)

### Test Case F: Normalize Audio OFF with Mismatch

**Input:**
- Tagged mode enabled
- Normalize audio: OFF
- Segments have different sample rates/channels

**Expected:**
- HTTP 400 error
- Message: "Segment X has sample_rate=Y, channels=Z, but target is 22050Hz/1ch. Enable 'Normalize audio' to fix this."

### Test Case G: Tagged Mode + Make SRT

**Input:**
- Tagged mode: ON
- Export SRT: ON
- Text with tags

**Expected:**
- Response includes `srt_filename` and `srt_download_url`
- MP3 download via `/download/{filename}`
- (Batch only) when `make_zip=true`, ZIP includes MP3 + SRT

# Golden curl tests (manual)

Assume:
- `BASE_URL` like `http://127.0.0.1:8080`
- `API_KEY` exported in your shell

## 0) Health
```bash
curl -fsS "$BASE_URL/health"
```
---

## Normal mode + SRT (lines)
```bash
curl -fsS -X POST "$BASE_URL/tts" \
  -H "Content-Type: application/json" \
  -H "X-API-Key: $API_KEY" \
  -d '{
    "model":"en_US-hfc_male-medium.onnx",
    "basename":"golden_srt_lines",
    "text":"Line one.\nLine two.",
    "pause_between_lines_ms": 300,
    "make_srt": true,
    "srt_mode": "lines"
  }'
```
---

## Tagged mode | voice map + SRT (segments)
```bash
curl -fsS -X POST "$BASE_URL/tts" \
  -H "Content-Type: application/json" \
  -H "X-API-Key: $API_KEY" \
  -d '{
    "model":"ignored_in_tagged.onnx",
    "basename":"golden_tagged_segments",
    "text":"[en]Hello world.[/en][es]Hola mundo.[/es]",
    "tagged_mode": true,
    "tagged_voice_map": {
      "en":"en_US-hfc_male-medium.onnx",
      "es":"es_ES-sharvard-medium.onnx"
    },
    "pause_ms_switch_lang": 180,
    "pause_ms_sentence_end": 350,
    "make_srt": true,
    "srt_mode": "segments"
  }'
```
---

## Batch + SRT (ZIP optional)
```bash
curl -fsS -X POST "$BASE_URL/batch" \
  -H "Content-Type: application/json" \
  -H "X-API-Key: $API_KEY" \
  -d '{
    "model":"en_US-hfc_male-medium.onnx",
    "basename_prefix":"golden_batch",
    "items":[
      {"text":"First item.\nSecond line."},
      {"text":"[en]One.[/en][es]Dos.[/es]"}
    ],
    "params":{
      "pause_between_lines_ms": 300,
      "mp3_quality": 3,
      "volume_pct": 100,
      "pitch_pct": 100,
      "srt_mode": "auto"
    },
    "make_srt": true,
    "make_zip": true,
    "async_mode": false
  }'
```
---

# How to download the files:

### Download MP3 and SRT (requires header)
examples:
```bash
curl -fsS -H "X-API-Key: $API_KEY" -o golden_srt_lines.mp3 \
  "$BASE_URL/download/golden_srt_lines.mp3"
```
---

```bash
curl -fsS -H "X-API-Key: $API_KEY" -o golden_srt_lines.srt \
  "$BASE_URL/downloadsrt/golden_srt_lines.srt"
```
---

### Required configs (Phase 2)
Phase 2 (Tagged multi-voice + SRT) requires these files to exist inside the container:

- `/app/configs/voices.json`
- `/app/configs/mixing.json`

If they are missing:
- Normal mode still works
- Tagged mode requests will return an actionable error indicating expected paths

### Docker / CI
CI builds from repo root using `-f api/Dockerfile .` so `configs/` is included.
