"""Upload a song, get separate stems back.

  pip install -r requirements.txt
  uvicorn app:app --reload --port 8000     ->  http://localhost:8000

POST /api/separate (multipart file) -> {"job_id": ...}
GET  /api/jobs/<id>                  -> {"status": "working|done|error", ...}
GET  /api/jobs/<id>/<stem>.wav       -> the separated track
Separation runs in a background thread so the request never blocks.
Uploads default to the experimental custom U-Net checkpoint in models/.
Choose Demucs in the upload form to use the pretrained backend instead.
"""
import os
import threading
import uuid
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, HTMLResponse

from separate import STEMS, separate

JOBS = Path("jobs"); JOBS.mkdir(exist_ok=True)
MAX_BYTES = 50 * 1024 * 1024
ALLOWED = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}
BACKENDS = {"custom", "demucs"}
DEFAULT_BACKEND = "custom"
DEFAULT_CHECKPOINT = Path(__file__).parent / "models" / "musdb18hq-epoch36.pt"
jobs = {}
separation_lock = threading.Lock()

app = FastAPI(title="Soundcheck")
app.mount("/static", StaticFiles(directory=Path(__file__).parent / "static"), name="static")

PAGE = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="theme-color" content="#f4f2ec">
  <title>Soundcheck</title>
  <style>
    :root{color-scheme:light;--paper:#f4f2ec;--surface:#fbfaf7;--ink:#20221e;--muted:#77776f;--line:#dcd9d0;--accent:#cf4d32;--accent-dark:#ae3b25;--green:#426b55;--mono:ui-monospace,"SFMono-Regular",Menlo,Monaco,Consolas,monospace;--sans:Inter,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}
    *{box-sizing:border-box}
    body{margin:0;background:var(--paper);color:var(--ink);font-family:var(--sans);-webkit-font-smoothing:antialiased}
    button,input{font:inherit}
    .page{max-width:1240px;margin:0 auto;padding:0 44px}
    .topbar{height:78px;display:flex;align-items:center;justify-content:space-between;border-bottom:1px solid var(--line)}
    .brand{display:flex;align-items:center;gap:12px;text-decoration:none;color:var(--ink)}
    .brand-mark{width:34px;height:34px;background:var(--accent);display:grid;place-items:center;color:#fff;font-family:var(--mono);font-size:12px;font-weight:700;letter-spacing:-1px}
    .brand-name{font-size:14px;font-weight:750;letter-spacing:.11em;text-transform:uppercase}
    .brand-sub{margin-left:7px;color:var(--muted);font-family:var(--mono);font-size:10px;letter-spacing:.08em;text-transform:uppercase}
    .top-meta{display:flex;align-items:center;gap:24px;color:var(--muted);font-family:var(--mono);font-size:10px;letter-spacing:.08em;text-transform:uppercase}
    .top-meta a{color:inherit;text-decoration:none}.top-meta a:hover{color:var(--accent)}
    .nav-links{display:flex;align-items:center;gap:22px}.nav-links a{padding:8px 0;border-bottom:1px solid transparent}.nav-links a.active{border-color:var(--accent);color:var(--ink)}
    .signal{display:inline-flex;align-items:center;gap:8px}.signal:before{content:"";width:7px;height:7px;border-radius:50%;background:var(--green)}
    main{padding:74px 0 96px}
    .intro{display:grid;grid-template-columns:1fr .78fr;gap:8%;align-items:end;margin-bottom:48px}
    .eyebrow,.section-label,.step,.file-meta,.result-meta{font-family:var(--mono);font-size:10px;letter-spacing:.12em;text-transform:uppercase}
    .eyebrow{display:flex;align-items:center;gap:10px;color:var(--accent);font-weight:700}
    .eyebrow:before{content:"";width:24px;height:1px;background:currentColor}
    h1{max-width:660px;margin:18px 0 0;font-size:clamp(48px,7vw,84px);line-height:.95;letter-spacing:-.075em;font-weight:650}
    h1 span{color:var(--accent)}
    .intro-copy{max-width:370px;margin:0 0 4px;color:#62635c;font-size:15px;line-height:1.7}
    .workbench{display:grid;grid-template-columns:1.05fr .95fr;border:1px solid var(--line);background:var(--surface);min-height:410px}
    .upload-panel{padding:34px 38px 32px;border-right:1px solid var(--line)}
    .panel-head{display:flex;align-items:center;justify-content:space-between;padding-bottom:20px;border-bottom:1px solid var(--line)}
    .backend-choice{display:grid;gap:8px;margin-top:18px}
    .backend-choice label{color:var(--muted);font-family:var(--mono);font-size:10px;letter-spacing:.1em;text-transform:uppercase}
    .backend-select{width:100%;border:1px solid var(--line);border-radius:0;background:#fff;color:var(--ink);padding:11px 12px;font-size:13px}
    .backend-select:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
    .backend-select:disabled{opacity:.6}
    .backend-hint{margin:0;color:var(--muted);font-size:12px;line-height:1.5}
    .section-label{color:var(--muted)}.step{color:var(--accent);font-weight:700}
    .dropzone{min-height:226px;margin-top:22px;padding:24px;border:1px dashed #c8c4ba;display:flex;flex-direction:column;align-items:center;justify-content:center;text-align:center;transition:border-color .18s,background .18s}
    .dropzone.is-over{border-color:var(--accent);background:#f8eee9}
    .upload-icon{width:44px;height:44px;margin-bottom:16px;border:1px solid var(--line);display:grid;place-items:center;color:var(--accent)}
    .upload-icon svg{width:19px;height:19px}
    .drop-title{margin:0;font-size:16px;font-weight:650;letter-spacing:-.02em}
    .drop-hint{margin:7px 0 17px;color:var(--muted);font-size:13px}
    .choose-button{border:0;background:var(--ink);color:white;padding:10px 15px;font-size:12px;font-weight:650;cursor:pointer;transition:background .18s}
    .choose-button:hover{background:var(--accent)}
    .file-row{display:none;align-items:center;justify-content:space-between;gap:12px;width:100%;max-width:400px;padding:12px 14px;background:#f0eee8;text-align:left}
    .file-row.visible{display:flex}.file-name{overflow:hidden;text-overflow:ellipsis;white-space:nowrap;font-size:13px;font-weight:600}.file-size{flex:none;color:var(--muted);font-family:var(--mono);font-size:10px}
    .file-input{position:absolute;width:1px;height:1px;padding:0;margin:-1px;overflow:hidden;clip:rect(0,0,0,0);white-space:nowrap;border:0}
    .file-input:focus-visible+.choose-button{outline:2px solid var(--accent);outline-offset:3px}
    .upload-footer{display:flex;align-items:center;justify-content:space-between;gap:16px;margin-top:20px}
    .limits{color:var(--muted);font-family:var(--mono);font-size:9px;line-height:1.7;letter-spacing:.045em;text-transform:uppercase}
    .primary{min-width:154px;display:flex;align-items:center;justify-content:space-between;gap:20px;border:0;background:var(--accent);color:#fff;padding:13px 15px;font-size:12px;font-weight:700;cursor:pointer;transition:background .18s,opacity .18s}
    .primary:hover:not(:disabled){background:var(--accent-dark)}.primary:disabled{cursor:not-allowed;opacity:.42}.primary .arrow{font-size:17px;font-weight:400;line-height:10px}
    .output-panel{padding:34px 38px 32px;display:flex;flex-direction:column}
    .output-panel .panel-head{margin-bottom:20px}
    .empty-state{flex:1;min-height:260px;display:flex;flex-direction:column;justify-content:center;align-items:flex-start;padding:8px 10px}
    .empty-symbol{display:flex;align-items:center;gap:5px;height:48px;margin-bottom:20px}
    .empty-symbol i{display:block;width:3px;background:#d6d2c8}.empty-symbol i:nth-child(1),.empty-symbol i:nth-child(7){height:13px}.empty-symbol i:nth-child(2),.empty-symbol i:nth-child(6){height:26px}.empty-symbol i:nth-child(3),.empty-symbol i:nth-child(5){height:38px}.empty-symbol i:nth-child(4){height:48px;background:var(--accent)}
    .empty-title{margin:0;font-size:23px;letter-spacing:-.045em;font-weight:600}.empty-copy{max-width:260px;margin:8px 0 0;color:var(--muted);font-size:13px;line-height:1.6}
    .status-wrap{display:none;padding:34px 10px 20px}.status-wrap.visible{display:block}
    .status-line{display:flex;align-items:center;justify-content:space-between;gap:14px}.status-title{font-size:20px;letter-spacing:-.04em;font-weight:600}.status-tag{color:var(--accent);font-family:var(--mono);font-size:10px;letter-spacing:.08em;text-transform:uppercase}
    .status-detail{margin:9px 0 22px;color:var(--muted);font-size:13px;line-height:1.6;overflow-wrap:anywhere}
    .progress{height:3px;background:#e7e4dc;overflow:hidden}.progress:after{content:"";display:block;width:34%;height:100%;background:var(--accent);animation:move 1.3s ease-in-out infinite alternate}
    @keyframes move{from{transform:translateX(0)}to{transform:translateX(190%)}}
    .results{display:none}.results.visible{display:block}.result-summary{margin:0 0 16px;color:var(--muted);font-size:13px}
    .stem-list{display:grid;gap:10px}.stem{padding:14px 15px 12px;border:1px solid var(--line);background:#fff}
    .stem-top{display:flex;align-items:center;justify-content:space-between;margin-bottom:10px}.stem h3{margin:0;font-size:13px;font-weight:700;text-transform:capitalize}.result-meta{color:var(--muted);font-size:9px}
    audio{display:block;width:100%;height:34px;accent-color:var(--accent)}
    .download{display:inline-block;margin-top:9px;color:var(--accent-dark);font-family:var(--mono);font-size:9px;letter-spacing:.06em;text-decoration:none;text-transform:uppercase}.download:hover{text-decoration:underline}
    .error{color:#a53d2c!important}
    [hidden]{display:none!important}
    .dj-intro{display:grid;grid-template-columns:1fr .7fr;gap:8%;align-items:end;margin-bottom:36px}.dj-intro h1{font-size:clamp(48px,6vw,72px)}
    .dj-console{background:#232722;color:#f0eee7;border:1px solid #333831;padding:26px 30px 22px;box-shadow:0 18px 42px #24271f16}
    .dj-console-head{display:flex;align-items:center;justify-content:space-between;gap:18px;padding-bottom:20px;border-bottom:1px solid #3b403a}
    .dj-track-label{display:flex;align-items:center;gap:12px;min-width:0}.dj-track-light{width:8px;height:8px;flex:none;border-radius:50%;background:#86b99a;box-shadow:0 0 12px #86b99a77}
    .dj-track-title{overflow:hidden;color:#f0eee7;font-size:14px;font-weight:650;text-overflow:ellipsis;white-space:nowrap}.dj-track-sub{margin-top:4px;color:#959a90;font-family:var(--mono);font-size:9px;letter-spacing:.09em;text-transform:uppercase}
    .dj-select{max-width:300px;border:1px solid #4a5048;border-radius:0;background:#2a2f29;color:#eae8e1;padding:10px 32px 10px 12px;font-size:11px;outline:none}.dj-select:focus{border-color:#d27257}
    .dj-wavebox{position:relative;margin:20px 0 16px;padding:0 0 9px;border-bottom:1px solid #3b403a}.dj-wavebox canvas{display:block;width:100%;height:72px;cursor:crosshair}.dj-wave-labels{display:flex;justify-content:space-between;color:#878c82;font-family:var(--mono);font-size:9px;letter-spacing:.06em;text-transform:uppercase}
    .dj-transport{display:flex;align-items:center;gap:14px;margin:17px 0 25px}.dj-play{min-width:116px;border:0;background:var(--accent);color:white;padding:11px 15px;text-align:left;font-size:11px;font-weight:700;cursor:pointer}.dj-play:hover:not(:disabled){background:#df6749}.dj-play:disabled{opacity:.45;cursor:not-allowed}.dj-stop{border:1px solid #50564e;background:transparent;color:#d2d0c8;padding:10px 13px;font-family:var(--mono);font-size:9px;letter-spacing:.08em;text-transform:uppercase;cursor:pointer}.dj-stop:hover:not(:disabled){border-color:#9da298;color:white}.dj-stop:disabled{opacity:.45;cursor:not-allowed}.dj-time{margin-left:auto;color:#c7c7bd;font-family:var(--mono);font-size:11px;font-variant-numeric:tabular-nums}.dj-time strong{color:#fff;font-weight:500}
    .master-row{display:flex;align-items:center;gap:20px;margin-top:19px;padding:16px 1px 0;border-top:1px solid #3b403a}.master-label{color:#afb1a7;font-family:var(--mono);font-size:9px;letter-spacing:.1em;text-transform:uppercase}.master-slider{width:min(250px,42vw);accent-color:#f0eee7}.master-value{min-width:42px;color:#f0eee7;font-family:var(--mono);font-size:10px}.dj-hint{margin-left:auto;color:#878c82;font-family:var(--mono);font-size:9px;letter-spacing:.04em;text-align:right}
    .dj-message{display:none;margin-top:14px;padding:13px 15px;border-left:2px solid var(--accent);background:#f2e8e2;color:#713e31;font-size:13px;line-height:1.55}.dj-message.visible{display:block}.dj-message a{color:inherit;font-weight:700}
    .dj-audio{display:none}
    .footnote{display:flex;justify-content:space-between;gap:18px;margin-top:20px;color:var(--muted);font-family:var(--mono);font-size:9px;letter-spacing:.06em;text-transform:uppercase}
    .footer{display:flex;flex-direction:column;align-items:flex-start;gap:12px;padding:19px 0;border-top:1px solid var(--line);color:var(--muted);font-family:var(--mono);font-size:9px;letter-spacing:.06em;text-transform:uppercase}
    .footer-note{display:flex;flex-wrap:wrap;gap:4px 16px}
    .team-links{display:flex;flex-wrap:wrap;gap:8px 18px}
    .team-links a{color:inherit;text-decoration:none}
    .team-links a:hover,.team-links a:focus-visible{color:var(--accent);text-decoration:underline}
    @media(max-width:760px){.page{padding:0 22px}.topbar{height:66px}.top-meta{gap:12px}.top-meta .signal{display:none}.nav-links{gap:14px}main{padding:52px 0 62px}.intro,.dj-intro{grid-template-columns:1fr;gap:19px;margin-bottom:30px}h1{font-size:clamp(52px,12vw,76px)}.intro-copy{max-width:500px}.workbench{grid-template-columns:1fr}.upload-panel{border-right:0;border-bottom:1px solid var(--line);padding:25px 24px}.output-panel{padding:25px 24px}.empty-state{min-height:210px}.footnote{flex-direction:column;gap:7px}.dj-console{padding:21px 19px}.channels{grid-template-columns:repeat(2,minmax(0,1fr))}.channel:nth-child(2){border-right:0}.channel:nth-child(-n+2){border-bottom:1px solid #3b403a}.channel{min-height:250px}.dj-hint{display:none}}
    @media(max-width:460px){.page{padding:0 16px}.brand-sub{display:none}.top-meta{font-size:9px}.upload-panel,.output-panel{padding:22px 18px}.dropzone{min-height:208px;padding:18px}.upload-footer{align-items:flex-start;flex-direction:column}.primary{width:100%}.footer{flex-direction:column;gap:8px}h1{font-size:50px}.dj-console{padding:17px 12px}.dj-console-head{align-items:flex-start;flex-direction:column}.dj-select{max-width:none;width:100%}.channel{padding:14px 9px}.channel-controls{gap:11px}.dj-transport{gap:8px}.dj-play{min-width:96px;padding:11px 10px}.dj-time{font-size:10px}}
    @media(prefers-reduced-motion:reduce){*,*:before,*:after{scroll-behavior:auto!important;animation-duration:.01ms!important;animation-iteration-count:1!important;transition-duration:.01ms!important}}
    .song-library{display:flex;align-items:center;gap:12px;flex-wrap:wrap;margin:0 0 20px;font:11px var(--mono);color:#b4b8ae}.song-library select{flex:1;max-width:420px}.song-list{display:grid;gap:18px}.song-card{border:1px solid #42483f;background:#2b3029;padding:22px}.song-heading{display:flex;justify-content:space-between;align-items:center;gap:20px}.song-heading h2{margin:0;font-size:18px;letter-spacing:-.02em;overflow-wrap:anywhere}.song-status{margin:8px 0 22px;color:#9fa597;font:10px var(--mono)}.song-sliders{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:28px}.song-control{--stem:#d16a4e;display:grid;grid-template-columns:1fr auto;gap:12px}.song-control[data-stem="drums"]{--stem:#e2b15e}.song-control[data-stem="bass"]{--stem:#86b99a}.song-control[data-stem="other"]{--stem:#83a6c7}.song-stem{font-size:12px;text-transform:capitalize;color:var(--stem);font-weight:650}.song-control output{font:10px var(--mono);color:#bbc0b3}.song-control input{grid-column:1/-1;width:100%;margin:0;accent-color:var(--stem);cursor:pointer}.song-control input:focus-visible{outline:2px solid var(--stem);outline-offset:6px}.dj-transport{flex-wrap:wrap}@media(max-width:760px){.song-sliders{grid-template-columns:repeat(2,minmax(0,1fr));gap:24px}.song-card{padding:18px}.song-library label{width:100%}.song-heading h2{font-size:15px}.song-library select{max-width:100%;min-width:0}.brand-name{font-size:12px;letter-spacing:.06em}}
    .tl{display:grid;grid-template-columns:172px minmax(0,1fr);margin:20px 0 8px;border:1px solid #3b403a;background:#1f231e;user-select:none;-webkit-user-select:none}
    .tl-labels{min-width:0;border-right:1px solid #3b403a}
    .tl-corner{height:28px;display:flex;align-items:center;padding:0 12px;border-bottom:1px solid #3b403a;color:#878c82;font:9px var(--mono);letter-spacing:.1em;text-transform:uppercase}
    .tl-label,.tl-label-empty{height:58px;border-bottom:1px solid #31362f}
    .tl-label{--song:#888;display:flex;flex-direction:column;justify-content:center;gap:5px;min-width:0;padding:0 12px 0 11px;border-left:4px solid var(--song)}
    .tl-label strong{overflow:hidden;color:#f0eee7;font-size:12px;font-weight:650;text-overflow:ellipsis;white-space:nowrap}
    .tl-label span{color:#9fa597;font:9px var(--mono);font-variant-numeric:tabular-nums}
    .tl-tracks{position:relative;min-width:0;overflow:hidden;cursor:crosshair}
    .tl-ruler{position:relative;height:28px;border-bottom:1px solid #3b403a}
    .tl-tick{position:absolute;top:0;bottom:0;padding:9px 0 0 5px;border-left:1px solid #3b403a;color:#878c82;font:9px var(--mono);white-space:nowrap;pointer-events:none}
    .tl-lane{position:relative;height:58px;border-bottom:1px solid #31362f}
    .tl-empty{height:58px;display:flex;align-items:center;padding:0 14px;color:#878c82;font-size:12px;border-bottom:1px solid #31362f}
    .tl-clip{--song:#888;position:absolute;top:7px;bottom:7px;min-width:8px;border-radius:3px;background:var(--song);box-shadow:inset 0 0 0 1px #0004;cursor:grab;overflow:hidden;touch-action:none}
    .tl-clip.dragging{cursor:grabbing;box-shadow:inset 0 0 0 1px #0004,0 4px 14px #0009}
    .tl-clip.muted{opacity:.35}
    .tl-clip:focus-visible{outline:2px solid #fff;outline-offset:2px}
    .tl-clip canvas{position:absolute;left:0;right:0;bottom:0;width:100%;height:calc(100% - 15px);pointer-events:none}
    .tl-name{position:absolute;top:2px;left:10px;right:10px;overflow:hidden;color:#141613;font-size:10px;font-weight:750;text-overflow:ellipsis;white-space:nowrap;pointer-events:none}
    .tl-handle{position:absolute;top:0;bottom:0;z-index:1;width:9px;cursor:ew-resize;touch-action:none}
    .tl-handle.in{left:0;border-left:3px solid #0004}.tl-handle.out{right:0;border-right:3px solid #0004}
    .tl-handle:hover,.tl-handle.active{background:#fff6}
    .tl-playhead{position:absolute;top:0;bottom:0;z-index:2;width:2px;margin-left:-1px;background:#fff;box-shadow:0 0 6px #000a;pointer-events:none}
    .tl-help{display:flex;justify-content:space-between;gap:14px;margin-bottom:4px;color:#878c82;font:9px var(--mono);letter-spacing:.04em}
    .song-card{--song:#888;border-left:4px solid var(--song)}
    .song-swatch{display:inline-block;width:10px;height:10px;margin-right:10px;border-radius:2px;background:var(--song);vertical-align:1px}
    .song-timing{display:flex;flex-wrap:wrap;align-items:flex-end;gap:14px;margin:-6px 0 22px;padding-bottom:20px;border-bottom:1px solid #3b403a}
    .song-timing label{display:grid;gap:6px;color:#9fa597;font:9px var(--mono);letter-spacing:.08em;text-transform:uppercase}
    .song-timing input{width:92px;border:1px solid #4a5048;border-radius:0;background:#232722;color:#f0eee7;padding:8px 9px;font:12px var(--mono)}
    .song-timing input:focus{outline:none;border-color:var(--song)}
    .song-timing input:disabled{opacity:.5}
    @media(max-width:760px){.tl{grid-template-columns:104px minmax(0,1fr)}.tl-help{flex-direction:column;gap:4px}}
  </style>
</head>
<body>
  <div class="page">
    <header class="topbar">
      <a class="brand" href="/" aria-label="Soundcheck home"><span class="brand-mark">SC</span><span><span class="brand-name">Soundcheck</span><span class="brand-sub">Audio workbench</span></span></a>
      <nav class="top-meta nav-links" aria-label="Main navigation"><a id="nav-separator" href="/">Separator</a><a id="nav-dj" href="/dj">DJ</a></nav>
    </header>
    <main>
      <div class="screen" id="separator-screen">
      <section class="intro">
        <div><div class="eyebrow">A cleaner way to hear the parts</div><h1>Pull the mix<br>apart<span>.</span></h1></div>
        <p class="intro-copy">Separate a finished track into vocals, drums, bass and everything else. Bring a file in, let it run, then listen to each part on its own.</p>
      </section>
      <section class="workbench" aria-label="Audio stem separator">
        <div class="upload-panel">
          <div class="panel-head"><span class="section-label">Source audio</span><span class="step">01 / Import</span></div>
          <div class="backend-choice">
            <label for="backend">Separation model</label>
            <select class="backend-select" id="backend">
              <option value="custom" selected>Custom U-Net · MUSDB18-HQ</option>
              <option value="demucs">Demucs · pretrained</option>
            </select>
            <p class="backend-hint">The experimental U-Net checkpoint is selected by default.</p>
          </div>
          <div class="dropzone" id="dropzone">
            <div class="upload-icon" aria-hidden="true"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6"><path d="M12 16V4m0 0L7.5 8.5M12 4l4.5 4.5M5 14v5h14v-5"/></svg></div>
            <p class="drop-title">Drop songs to get started</p>
            <p class="drop-hint">or choose up to 8 songs from your computer</p>
            <div class="file-row" id="file-row"><span class="file-name" id="file-name"></span><span class="file-size" id="file-size"></span></div>
            <input class="file-input" type="file" id="f" multiple accept=".wav,.mp3,.flac,.ogg,.m4a,audio/*" aria-label="Choose audio files">
            <button class="choose-button" id="choose" type="button">Choose audio</button>
          </div>
          <div class="upload-footer"><span class="limits">WAV · MP3 · FLAC · OGG · M4A<br>50 MB per song · Processing can take a few minutes</span><button class="primary" id="start" type="button" disabled><span>Separate songs</span><span class="arrow" aria-hidden="true">↗</span></button></div>
        </div>
        <div class="output-panel">
          <div class="panel-head"><span class="section-label">Your stems</span><span class="step" id="output-step">02 / Listen</span></div>
          <div class="empty-state" id="empty-state"><div class="empty-symbol" aria-hidden="true"><i></i><i></i><i></i><i></i><i></i><i></i><i></i></div><h2 class="empty-title">Four parts. One track.</h2><p class="empty-copy">Your separated audio will appear here, ready to preview and download.</p></div>
          <div class="status-wrap" id="status-wrap" role="status" aria-live="polite"><div class="status-line"><span class="status-title" id="status-title">Preparing your track</span><span class="status-tag" id="status-tag">Working</span></div><p class="status-detail" id="status-detail">Keep this page open while the mix is separated.</p><div class="progress" id="progress"></div></div>
          <div class="results" id="results"></div>
        </div>
      </section>
      <div class="footnote" id="how-it-works"><span>01 — Upload your mix</span><span>02 — Separate the stems</span><span>03 — Preview and download</span></div>
      </div>
      <section class="screen" id="dj-screen" hidden>
        <section class="dj-intro"><div><div class="eyebrow">Live stem control</div><h1>Ride the<br>levels<span>.</span></h1></div><p class="intro-copy">Four sliders for every song. Place each song on the timeline, trim it, and layer songs or play them back to back.</p></section>
        <section class="dj-console" aria-label="DJ stem mixer">
          <div class="dj-console-head"><div class="dj-track-label"><span class="dj-track-light"></span><div><div class="dj-track-title" id="dj-track-title">Your songs. Your mix.</div><div class="dj-track-sub">Four sliders per song</div></div></div></div>
          <div class="tl" id="timeline" aria-label="Mix timeline">
            <div class="tl-labels" id="tl-labels"><div class="tl-corner">Mix timeline</div><div class="tl-label-empty" id="tl-label-empty"></div></div>
            <div class="tl-tracks" id="tl-tracks"><div class="tl-ruler" id="tl-ruler"></div><div class="tl-empty" id="tl-empty">Add a song below to place it on the timeline.</div><div class="tl-playhead" id="tl-playhead" hidden></div></div>
          </div>
          <div class="tl-help"><span>Drag a song to move it · drag its edges to trim it</span><span>Click empty space to move the playhead · arrow keys nudge a selected song</span></div>
          <div class="dj-transport"><button class="dj-play" id="dj-play" type="button" disabled>▶ &nbsp; Play mix</button><button class="dj-stop" id="dj-stop" type="button" disabled>Stop</button><button class="dj-stop" id="export-mix" disabled>Export WAV</button><div class="dj-time"><strong id="dj-current">00:00</strong> / <span id="dj-duration">00:00</span></div></div>
          <div class="song-library"><label for="add-song-select">Add a song</label><select id="add-song-select" class="dj-select"><option>Loading songs…</option></select><button class="dj-stop" id="add-song" type="button">Add song</button><span id="song-count">0 / 8 songs</span></div>
          <div id="songs" class="song-list"></div>
          <div class="master-row"><span class="master-label">Master</span><input class="master-slider" id="master-volume" type="range" min="0" max="120" value="100" aria-label="Master volume"><span class="master-value" id="master-value">0.0 dB</span><span class="dj-hint">Set any slider to zero to leave that part out</span></div>
          <div class="dj-message" id="dj-message" role="status" aria-live="polite"></div>
          <div id="dj-audios" class="dj-audio"></div>
        </section>
        <div class="footnote"><span>01 — Add your songs</span><span>02 — Arrange and trim on the timeline</span><span>03 — Balance four parts per song</span></div>
      </section>
    </main>
    <footer class="footer">
      <div class="footer-note">
        <span>Soundcheck · Made for listening closer</span>
        <span>For educational purposes only.</span>
      </div>
      <nav class="team-links" aria-label="Project team on LinkedIn">
        <a href="https://www.linkedin.com/in/shivank-bhar/" target="_blank" rel="noopener noreferrer">Shivank Bhargava</a>
        <a href="https://www.linkedin.com/in/anirudh-aravind08/" target="_blank" rel="noopener noreferrer">Anirudh Aravind</a>
        <a href="https://www.linkedin.com/in/gabrael-ramos/" target="_blank" rel="noopener noreferrer">Gabrael Ramos</a>
        <a href="https://www.linkedin.com/in/prabhav-dasari/" target="_blank" rel="noopener noreferrer">Prabhav Dasari</a>
      </nav>
    </footer>
  </div>
  <script src="/static/workbench.js" defer></script>
</body>
</html>"""


@app.get("/", response_class=HTMLResponse)
def index():
    return PAGE


@app.get("/dj", response_class=HTMLResponse)
def dj():
    return PAGE


@app.get("/api/jobs")
def available_jobs():
    found = []
    for job_dir in JOBS.iterdir():
        if not job_dir.is_dir():
            continue
        audio_file = next((path for path in job_dir.iterdir()
                           if path.is_file() and path.suffix.lower() in ALLOWED), None)
        if audio_file is None:
            continue
        stem_files = [stem for stem in STEMS if (job_dir / "stems" / f"{stem}.wav").is_file()]
        state = jobs.get(job_dir.name, {})
        status = state.get("status", "done" if len(stem_files) == len(STEMS) else "working")
        if status == "done" and len(stem_files) != len(STEMS):
            status = "working"
        found.append({
            "job_id": job_dir.name,
            "status": status,
            "filename": state.get("filename") or (audio_file.stem if audio_file and audio_file.stem != "input" else f"Separated mix · {job_dir.name[:6]}"),
            "stems": stem_files,
            "modified": job_dir.stat().st_mtime,
        })
    found.sort(key=lambda job: job["modified"], reverse=True)
    return {"jobs": found}


async def validate_upload(file):
    name = Path((file.filename or "").replace("\\", "/")).name
    if not name or Path(name).suffix.lower() not in ALLOWED:
        raise HTTPException(400, "Please upload WAV, MP3, FLAC, OGG or M4A files")
    data = await file.read(MAX_BYTES + 1)
    if not data or len(data) > MAX_BYTES:
        raise HTTPException(400, "Each song must be nonempty and 50 MB or smaller")
    return name, data


def validate_backend(backend):
    if backend not in BACKENDS:
        raise HTTPException(400, "Choose either the custom U-Net or Demucs backend")
    return backend


def queue_song(name, data, backend=DEFAULT_BACKEND):
    job_id = uuid.uuid4().hex[:12]
    job_dir = JOBS / job_id
    job_dir.mkdir()
    song = job_dir / name
    song.write_bytes(data)
    base = {"filename": Path(name).stem, "backend": backend}
    jobs[job_id] = {**base, "status": "queued"}
    checkpoint = None
    if backend == "custom":
        checkpoint = os.environ.get("AIC_CHECKPOINT") or str(DEFAULT_CHECKPOINT)

    def work():
        with separation_lock:
            jobs[job_id] = {**base, "status": "working"}
            try:
                separate(song, job_dir / "stems", backend=backend,
                         checkpoint=checkpoint)
                jobs[job_id] = {**base, "status": "done", "stems": list(STEMS)}
            except Exception as exc:
                jobs[job_id] = {**base, "status": "error", "error": str(exc)}
    threading.Thread(target=work, daemon=True).start()
    return {"job_id": job_id, "filename": Path(name).stem, "backend": backend}


@app.post("/api/separate")
async def start(file: UploadFile = File(...),
                backend: Annotated[str, Form()] = DEFAULT_BACKEND):
    backend = validate_backend(backend)
    return queue_song(*await validate_upload(file), backend=backend)


@app.post("/api/separate-batch")
async def start_batch(files: list[UploadFile] = File(...),
                      backend: Annotated[str, Form()] = DEFAULT_BACKEND):
    backend = validate_backend(backend)
    if not 1 <= len(files) <= 8:
        raise HTTPException(400, "Choose between 1 and 8 songs")
    # Validate the entire batch before queueing any work.
    uploads = [await validate_upload(file) for file in files]
    return {"jobs": [queue_song(name, data, backend=backend) for name, data in uploads]}


@app.get("/api/jobs/{job_id}")
def status(job_id: str):
    if job_id in jobs:
        return jobs[job_id]
    job_dir = JOBS / job_id
    stem_files = [stem for stem in STEMS if (job_dir / "stems" / f"{stem}.wav").is_file()]
    if len(stem_files) == len(STEMS):
        audio_file = next((path for path in job_dir.iterdir() if path.is_file()), None)
        filename = audio_file.stem if audio_file and audio_file.stem != "input" else f"Separated mix · {job_id[:6]}"
        return {"status": "done", "filename": filename, "stems": stem_files}
    raise HTTPException(404, "Unknown job")


@app.get("/api/jobs/{job_id}/{stem}.wav")
def stem_file(job_id: str, stem: str):
    path = JOBS / job_id / "stems" / f"{stem}.wav"
    if stem not in STEMS or not path.is_file():
        raise HTTPException(404, "No such stem")
    return FileResponse(path, media_type="audio/wav", filename=f"{stem}.wav")
