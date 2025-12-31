import os
import re
import subprocess
import uuid
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException, Header
from fastapi.responses import HTMLResponse, FileResponse
from pydantic import BaseModel, Field

PIPER_VOICES_DIR = Path(os.environ.get("PIPER_VOICES_DIR", "/data/piper_voices"))
OUT_DIR = Path(os.environ.get("TTS_OUTPUT_DIR", "/data/output"))
TMP_DIR = Path(os.environ.get("TTS_TMP_DIR", "/data/tmp"))
PUBLIC_BASE_URL = os.environ.get("PUBLIC_BASE_URL", "http://localhost:8080")
API_KEY = os.environ.get("TTS_API_KEY", "")

OUT_DIR.mkdir(parents=True, exist_ok=True)
TMP_DIR.mkdir(parents=True, exist_ok=True)

SAFE_NAME = re.compile(r"[^a-zA-Z0-9._-]+")
app = FastAPI(title="TTS Lite (Piper)")

def require_api_key(x_api_key: Optional[str]):
    # If API key env var is unset, allow all (dev mode).
    if not API_KEY:
        return
    if x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Unauthorized (missing or invalid X-API-Key)")

class TTSRequest(BaseModel):
    model: str = Field(..., description="Model filename in piper_voices dir (must end with .onnx)")
    text: str = Field(..., min_length=1, max_length=8000)
    basename: Optional[str] = Field(None, description="Output filename base (optional)")
    length_scale: Optional[float] = Field(None, ge=0.5, le=2.0)

@app.get("/health")
def health():
    return {
        "status": "ok",
        "voices_dir": str(PIPER_VOICES_DIR),
        "base_url": PUBLIC_BASE_URL,
        "auth": "x-api-key" if API_KEY else "disabled",
    }

@app.get("/voices")
def voices(x_api_key: Optional[str] = Header(default=None)):
    require_api_key(x_api_key)
    models = sorted([p.name for p in PIPER_VOICES_DIR.glob("*.onnx")])
    return {"voices": models}

@app.post("/tts")
def tts(req: TTSRequest, x_api_key: Optional[str] = Header(default=None)):
    require_api_key(x_api_key)

    if not req.model.endswith(".onnx"):
        raise HTTPException(status_code=400, detail="model must end with .onnx")

    model_path = (PIPER_VOICES_DIR / req.model).resolve()
    if not str(model_path).startswith(str(PIPER_VOICES_DIR.resolve())):
        raise HTTPException(status_code=400, detail="Invalid model path")
    if not model_path.exists():
        raise HTTPException(status_code=404, detail=f"Model not found: {req.model}")

    base = req.basename or f"tts_{uuid.uuid4().hex[:10]}"
    base = SAFE_NAME.sub("_", base).strip("_")
    wav_path = TMP_DIR / f"{base}.wav"
    mp3_path = OUT_DIR / f"{base}.mp3"

    cmd = ["python", "-m", "piper", "--model", str(model_path), "--output_file", str(wav_path)]
    if req.length_scale is not None:
        cmd += ["--length-scale", str(req.length_scale)]

    try:
        subprocess.run(
            cmd,
            input=req.text.encode("utf-8"),
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
    except subprocess.CalledProcessError as e:
        raise HTTPException(status_code=500, detail=f"piper failed: {e.stderr.decode(errors='ignore')}")

    try:
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(wav_path), "-codec:a", "libmp3lame", "-q:a", "3", str(mp3_path)],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
    except subprocess.CalledProcessError as e:
        raise HTTPException(status_code=500, detail=f"ffmpeg failed: {e.stderr.decode(errors='ignore')}")
    finally:
        wav_path.unlink(missing_ok=True)

    filename = mp3_path.name
    # Note: download requires header auth; UI fetches it as a blob.
    return {
        "basename": base,
        "filename": filename,
        "download_url": f"{PUBLIC_BASE_URL}/download/{filename}",
        "model": req.model,
    }

@app.get("/download/{filename}")
def download(filename: str, x_api_key: Optional[str] = Header(default=None)):
    require_api_key(x_api_key)

    if "/" in filename or "\\" in filename or not filename.endswith(".mp3"):
        raise HTTPException(status_code=400, detail="Invalid filename")

    target = (OUT_DIR / filename).resolve()
    if not str(target).startswith(str(OUT_DIR.resolve())):
        raise HTTPException(status_code=400, detail="Invalid filename")
    if not target.exists():
        raise HTTPException(status_code=404, detail="File not found")

    return FileResponse(path=target, media_type="audio/mpeg", filename=filename)

UI_HTML = f"""
<!doctype html>
<html>
<head>
  <meta charset="utf-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1"/>
  <title>TTS Lite</title>
  <style>
    :root {{
      --bg: #0b0f17;
      --card: #121a27;
      --muted: #92a2bd;
      --text: #e7eefc;
      --accent: #7aa2ff;
      --border: #22324a;
      --good: #40c057;
      --bad: #ff6b6b;
    }}
    body {{
      margin: 0; padding: 0;
      font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, Arial;
      background: radial-gradient(1200px 600px at 20% 0%, #101a2d, var(--bg));
      color: var(--text);
    }}
    .wrap {{ max-width: 1100px; margin: 0 auto; padding: 24px; }}
    .top {{
      display:flex; gap:14px; align-items:center; justify-content:space-between; flex-wrap:wrap;
      margin-bottom: 14px;
    }}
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
    textarea {{ min-height: 220px; resize: vertical; }}
    .row {{ display:flex; gap: 10px; flex-wrap:wrap; }}
    .row > .col {{ flex: 1; min-width: 220px; }}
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
    button:disabled {{
      opacity: 0.6;
      cursor: not-allowed;
    }}
    .status {{
      font-size: 12px; color: var(--muted);
      margin-top: 10px;
      display:flex; gap: 10px; align-items:center; flex-wrap:wrap;
    }}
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
    .hitem .meta .left {{ display:flex; gap: 10px; flex-wrap:wrap; align-items:center; }}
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
  <div class="wrap">
    <div class="top">
      <div class="brand">
        <h1>TTS Lite</h1>
        <div class="sub">Internal, single-user TTS (Piper) • HTTPS via HAProxy • API key protected</div>
      </div>
      <div class="pill">
        <span>Base URL:</span>
        <span class="mono">{PUBLIC_BASE_URL}</span>
      </div>
    </div>

    <div class="grid">
      <div class="card">
        <div class="tabs">
          <div class="tab active" data-tab="convert">Convert</div>
          <div class="tab" data-tab="presets">Presets</div>
          <div class="tab" data-tab="history">History</div>
          <div class="tab" data-tab="tools">Tools</div>
        </div>

        <div id="tab-convert">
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
const BASE = "{PUBLIC_BASE_URL}";
let lastResult = null;
let lastBlobUrl = null;

const LS_KEYS = {{
  presets: "ttsLite.presets.v1",
  history: "ttsLite.history.v1",
  apiKey:  "ttsLite.apiKey.v1",
}};

const defaultPresets = [
  {{
    name: "IG Hook (short)",
    basename: "hook_001",
    lengthScale: "",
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
      ["convert","presets","history","tools"].forEach(n => {{
        document.getElementById("tab-" + n).style.display = (n === name) ? "block" : "none";
      }});
      if (name === "history") refreshHistory();
      if (name === "tools") refreshTools();
    }});
  }});
}}

function getApiKey() {{
  return document.getElementById("apiKey").value;
}}

function persistApiKey() {{
  const k = getApiKey();
  if (k) localStorage.setItem(LS_KEYS.apiKey, k);
}}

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

function clearText() {{
  document.getElementById("text").value = "";
  document.getElementById("basename").value = "";
  document.getElementById("lengthScale").value = "";
  setStatus("idle","Cleared.");
  refreshTools();
}}

function currentPayload() {{
  const model = document.getElementById("voice").value || "";
  const text = document.getElementById("text").value || "";
  const basename = document.getElementById("basename").value || null;
  const lengthScaleRaw = document.getElementById("lengthScale").value;
  const payload = {{
    model: model,
    text: text,
    basename: basename
  }};
  if (lengthScaleRaw) payload.length_scale = parseFloat(lengthScaleRaw);
  return payload;
}}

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

async function convert() {{
  const key = getApiKey();
  if (!key) {{ setStatus("bad","Missing API key."); return; }}
  persistApiKey();

  const payload = currentPayload();
  if (!payload.model) {{ setStatus("bad","Pick a voice model (Load voices first)."); return; }}
  if (!payload.text || payload.text.trim().length < 1) {{ setStatus("bad","Text is empty."); return; }}

  document.getElementById("btnConvert").disabled = true;
  setStatus("idle","Converting...");

  // POST /tts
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

  // Fetch MP3 as blob (download endpoint requires header)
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
    textPreview: (payload.text || "").slice(0, 180),
    length_scale: payload.length_scale || null
  }});

  document.getElementById("btnConvert").disabled = false;
  refreshTools();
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
  const idx = parseInt(document.getElementById("presetSelect").value || "0", 10);
  const p = presets[idx];
  if (!p) return;

  document.querySelector('.tab[data-tab="convert"]').click();
  document.getElementById("basename").value = p.basename || "";
  document.getElementById("text").value = p.text || "";
  document.getElementById("lengthScale").value = p.lengthScale || "";

  setStatus("good","Preset applied: " + p.name);
  refreshTools();
}}

function savePreset() {{
  const name = (document.getElementById("presetName").value || "").trim();
  if (!name) {{ setStatus("bad","Preset name is empty."); return; }}

  const p = {{
    name: name,
    basename: document.getElementById("basename").value || "",
    lengthScale: document.getElementById("lengthScale").value || "",
    text: document.getElementById("text").value || ""
  }};

  const presets = getPresets();
  // overwrite if same name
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
  // cap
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
  // Try to set voice to match
  const voiceSel = document.getElementById("voice");
  if (voiceSel && [...voiceSel.options].some(o => o.value === it.model)) {{
    voiceSel.value = it.model;
  }}
  document.getElementById("basename").value = it.basename || "";
  document.getElementById("text").value = it.textPreview || "";
  document.getElementById("lengthScale").value = it.length_scale ? String(it.length_scale) : "";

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

