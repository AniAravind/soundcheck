"""Upload a song, get separate stems back.

  pip install -r requirements.txt
  uvicorn app:app --reload --port 8000     ->  http://localhost:8000

POST /api/separate (multipart file) -> {"job_id": ...}
GET  /api/jobs/<id>                  -> {"status": "working|done|error", ...}
GET  /api/jobs/<id>/<stem>.wav       -> the separated track
Separation runs in a background thread so the request never blocks.
Default backend is Demucs (pretrained); set AIC_BACKEND=custom and
AIC_CHECKPOINT=checkpoints/best.pt to use our trained U-Net instead.
"""
import os
import threading
import uuid
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse

from separate import STEMS, separate

JOBS = Path("jobs"); JOBS.mkdir(exist_ok=True)
MAX_BYTES = 50 * 1024 * 1024
ALLOWED = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}
jobs = {}

app = FastAPI(title="AIC Stem Separator")

PAGE = """<!doctype html><html><head><title>AIC Stem Separator</title>
<style>body{font-family:system-ui;max-width:720px;margin:40px auto;padding:0 16px}
audio{width:100%} .stem{margin:18px 0} button{padding:10px 18px;font-size:16px}</style>
</head><body><h1>AIC Stem Separator</h1>
<p>Upload a song and get separate tracks for vocals, drums, bass and other.</p>
<input type="file" id="f" accept="audio/*"> <button onclick="go()">Separate</button>
<p id="s"></p><div id="out"></div>
<script>
async function go(){
  const file=document.getElementById('f').files[0];
  if(!file){alert('Choose a song first');return}
  const s=document.getElementById('s'),out=document.getElementById('out');
  out.innerHTML=''; s.textContent='Uploading...';
  const fd=new FormData(); fd.append('file',file);
  const r=await fetch('/api/separate',{method:'POST',body:fd});
  if(!r.ok){s.textContent='Upload failed: '+(await r.text());return}
  const {job_id}=await r.json(); s.textContent='Separating... this can take a few minutes.';
  while(true){
    await new Promise(x=>setTimeout(x,3000));
    const j=await (await fetch('/api/jobs/'+job_id)).json();
    if(j.status==='done'){
      s.textContent='Done:';
      out.innerHTML=j.stems.map(st=>`<div class="stem"><h3>${st}</h3>
        <audio controls src="/api/jobs/${job_id}/${st}.wav"></audio><br>
        <a href="/api/jobs/${job_id}/${st}.wav" download>Download ${st}.wav</a></div>`).join('');
      return}
    if(j.status==='error'){s.textContent='Error: '+j.error;return}
  }
}
</script></body></html>"""


@app.get("/", response_class=HTMLResponse)
def index():
    return PAGE


@app.post("/api/separate")
async def start(file: UploadFile = File(...)):
    if Path(file.filename).suffix.lower() not in ALLOWED:
        raise HTTPException(400, "Please upload a WAV, MP3, FLAC, OGG or M4A file")
    data = await file.read()
    if len(data) > MAX_BYTES:
        raise HTTPException(400, "File is over the 50 MB limit")
    job_id = uuid.uuid4().hex[:12]
    job_dir = JOBS / job_id; job_dir.mkdir()
    song = job_dir / ("input" + Path(file.filename).suffix.lower())
    song.write_bytes(data)
    jobs[job_id] = {"status": "working"}

    def work():
        try:
            separate(song, job_dir / "stems",
                     backend=os.environ.get("AIC_BACKEND", "demucs"),
                     checkpoint=os.environ.get("AIC_CHECKPOINT") or None)
            jobs[job_id] = {"status": "done", "stems": list(STEMS)}
        except Exception as exc:  # surfaced to the page, not hidden
            jobs[job_id] = {"status": "error", "error": str(exc)}

    threading.Thread(target=work, daemon=True).start()
    return {"job_id": job_id}


@app.get("/api/jobs/{job_id}")
def status(job_id: str):
    if job_id not in jobs:
        raise HTTPException(404, "Unknown job")
    return jobs[job_id]


@app.get("/api/jobs/{job_id}/{stem}.wav")
def stem_file(job_id: str, stem: str):
    path = JOBS / job_id / "stems" / f"{stem}.wav"
    if stem not in STEMS or not path.is_file():
        raise HTTPException(404, "No such stem")
    return FileResponse(path, media_type="audio/wav", filename=f"{stem}.wav")
