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

PAGE = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="theme-color" content="#f4f2ec">
  <title>Stem / Audio Workbench</title>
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
    .channels{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));border:1px solid #3b403a}.channel{--channel:#d16a4e;min-height:270px;padding:17px 17px 15px;border-right:1px solid #3b403a}.channel:last-child{border-right:0}.channel[data-stem="drums"]{--channel:#e2b15e}.channel[data-stem="bass"]{--channel:#86b99a}.channel[data-stem="other"]{--channel:#83a6c7}
    .channel-head{display:flex;align-items:flex-start;justify-content:space-between;gap:8px}.channel-id{color:#7d8279;font-family:var(--mono);font-size:9px;letter-spacing:.08em}.channel-name{margin-top:6px;color:#f0eee7;font-size:14px;font-weight:650;text-transform:capitalize}.channel-color{width:7px;height:7px;margin-top:2px;border-radius:50%;background:var(--channel)}
    .channel-controls{height:151px;display:flex;align-items:center;justify-content:center;gap:17px;margin:8px 0 10px}.meter{height:126px;width:8px;display:flex;flex-direction:column;justify-content:flex-end;gap:3px}.meter i{display:block;height:6px;background:#41463f;transition:background .08s}.meter i.lit{background:var(--channel)}
    .fader-wrap{height:145px;display:flex;flex-direction:column;align-items:center;justify-content:space-between}.fader{width:115px;height:18px;margin:0;accent-color:var(--channel);cursor:pointer;transform:rotate(-90deg);transform-origin:center;appearance:none;background:transparent}.fader::-webkit-slider-runnable-track{height:3px;background:#545951}.fader::-moz-range-track{height:3px;background:#545951}.fader::-webkit-slider-thumb{width:13px;height:20px;margin-top:-8px;border-radius:1px;background:#e9e7df;appearance:none}.fader::-moz-range-thumb{width:13px;height:20px;border:0;border-radius:1px;background:#e9e7df}.fader-value{color:#d7d6cd;font-family:var(--mono);font-size:9px;font-variant-numeric:tabular-nums}
    .channel-bottom{display:flex;justify-content:center;gap:7px}.channel-btn{min-width:43px;border:1px solid #555a53;background:transparent;color:#c5c5bc;padding:6px 7px;font-family:var(--mono);font-size:9px;letter-spacing:.05em;cursor:pointer}.channel-btn:hover,.channel-btn.on{border-color:var(--channel);background:color-mix(in srgb,var(--channel) 16%,transparent);color:var(--channel)}
    .master-row{display:flex;align-items:center;gap:20px;margin-top:19px;padding:16px 1px 0;border-top:1px solid #3b403a}.master-label{color:#afb1a7;font-family:var(--mono);font-size:9px;letter-spacing:.1em;text-transform:uppercase}.master-slider{width:min(250px,42vw);accent-color:#f0eee7}.master-value{min-width:42px;color:#f0eee7;font-family:var(--mono);font-size:10px}.dj-hint{margin-left:auto;color:#878c82;font-family:var(--mono);font-size:9px;letter-spacing:.04em;text-align:right}
    .dj-message{display:none;margin-top:14px;padding:13px 15px;border-left:2px solid var(--accent);background:#f2e8e2;color:#713e31;font-size:13px;line-height:1.55}.dj-message.visible{display:block}.dj-message a{color:inherit;font-weight:700}
    .dj-audio{display:none}
    .footnote{display:flex;justify-content:space-between;gap:18px;margin-top:20px;color:var(--muted);font-family:var(--mono);font-size:9px;letter-spacing:.06em;text-transform:uppercase}
    .footer{display:flex;justify-content:space-between;gap:24px;padding:19px 0;border-top:1px solid var(--line);color:var(--muted);font-family:var(--mono);font-size:9px;letter-spacing:.06em;text-transform:uppercase}
    @media(max-width:760px){.page{padding:0 22px}.topbar{height:66px}.top-meta{gap:12px}.top-meta .signal{display:none}.nav-links{gap:14px}main{padding:52px 0 62px}.intro,.dj-intro{grid-template-columns:1fr;gap:19px;margin-bottom:30px}h1{font-size:clamp(52px,12vw,76px)}.intro-copy{max-width:500px}.workbench{grid-template-columns:1fr}.upload-panel{border-right:0;border-bottom:1px solid var(--line);padding:25px 24px}.output-panel{padding:25px 24px}.empty-state{min-height:210px}.footnote{flex-direction:column;gap:7px}.dj-console{padding:21px 19px}.channels{grid-template-columns:repeat(2,minmax(0,1fr))}.channel:nth-child(2){border-right:0}.channel:nth-child(-n+2){border-bottom:1px solid #3b403a}.channel{min-height:250px}.dj-hint{display:none}}
    @media(max-width:460px){.page{padding:0 16px}.brand-sub{display:none}.top-meta{font-size:9px}.upload-panel,.output-panel{padding:22px 18px}.dropzone{min-height:208px;padding:18px}.upload-footer{align-items:flex-start;flex-direction:column}.primary{width:100%}.footer{flex-direction:column;gap:8px}h1{font-size:50px}.dj-console{padding:17px 12px}.dj-console-head{align-items:flex-start;flex-direction:column}.dj-select{max-width:none;width:100%}.channel{padding:14px 9px}.channel-controls{gap:11px}.dj-transport{gap:8px}.dj-play{min-width:96px;padding:11px 10px}.dj-time{font-size:10px}}
    @media(prefers-reduced-motion:reduce){*,*:before,*:after{scroll-behavior:auto!important;animation-duration:.01ms!important;animation-iteration-count:1!important;transition-duration:.01ms!important}}
  </style>
</head>
<body>
  <div class="page">
    <header class="topbar">
      <a class="brand" href="/" aria-label="Stem Audio Workbench home"><span class="brand-mark">S/4</span><span><span class="brand-name">Stem</span><span class="brand-sub">Audio workbench</span></span></a>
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
          <div class="dropzone" id="dropzone">
            <div class="upload-icon" aria-hidden="true"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6"><path d="M12 16V4m0 0L7.5 8.5M12 4l4.5 4.5M5 14v5h14v-5"/></svg></div>
            <p class="drop-title">Drop a track to get started</p>
            <p class="drop-hint">or choose a file from your computer</p>
            <div class="file-row" id="file-row"><span class="file-name" id="file-name"></span><span class="file-size" id="file-size"></span></div>
            <input class="file-input" type="file" id="f" accept=".wav,.mp3,.flac,.ogg,.m4a,audio/*" aria-label="Choose audio file">
            <button class="choose-button" id="choose" type="button">Choose audio</button>
          </div>
          <div class="upload-footer"><span class="limits">WAV · MP3 · FLAC · OGG · M4A<br>50 MB max · Processing can take a few minutes</span><button class="primary" id="start" type="button" disabled><span>Separate track</span><span class="arrow" aria-hidden="true">↗</span></button></div>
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
        <section class="dj-intro"><div><div class="eyebrow">Live stem control</div><h1>Ride the<br>levels<span>.</span></h1></div><p class="intro-copy">A small, hands-on mixer for your separated track. Bring any stem forward or tuck it back while the rest of the mix keeps moving.</p></section>
        <section class="dj-console" aria-label="DJ stem mixer">
          <div class="dj-console-head"><div class="dj-track-label"><span class="dj-track-light"></span><div><div class="dj-track-title" id="dj-track-title">Choose a separated track</div><div class="dj-track-sub">Four stem deck · Live level control</div></div></div><select id="job-select" class="dj-select" aria-label="Choose a separated track"><option value="">Loading tracks…</option></select></div>
          <div class="dj-wavebox"><canvas id="dj-waveform" aria-label="Mix timeline. Click to seek."></canvas><div class="dj-wave-labels"><span>Mix timeline</span><span>Click to seek</span></div></div>
          <div class="dj-transport"><button class="dj-play" id="dj-play" type="button" disabled>▶ &nbsp; Play mix</button><button class="dj-stop" id="dj-stop" type="button" disabled>Stop</button><div class="dj-time"><strong id="dj-current">00:00</strong> / <span id="dj-duration">00:00</span></div></div>
          <div class="channels" id="channels">
            <article class="channel" data-stem="vocals"><div class="channel-head"><div><div class="channel-id">CH 01</div><div class="channel-name">Vocals</div></div><span class="channel-color"></span></div><div class="channel-controls"><div class="meter" data-meter="vocals"></div><div class="fader-wrap"><input class="fader" data-volume="vocals" type="range" min="0" max="120" value="100" aria-label="Vocals volume"><span class="fader-value" data-value="vocals">0.0 dB</span></div></div><div class="channel-bottom"><button class="channel-btn" data-mute="vocals" type="button" aria-label="Mute vocals">MUTE</button><button class="channel-btn" data-solo="vocals" type="button" aria-label="Solo vocals">SOLO</button></div></article>
            <article class="channel" data-stem="drums"><div class="channel-head"><div><div class="channel-id">CH 02</div><div class="channel-name">Drums</div></div><span class="channel-color"></span></div><div class="channel-controls"><div class="meter" data-meter="drums"></div><div class="fader-wrap"><input class="fader" data-volume="drums" type="range" min="0" max="120" value="100" aria-label="Drums volume"><span class="fader-value" data-value="drums">0.0 dB</span></div></div><div class="channel-bottom"><button class="channel-btn" data-mute="drums" type="button" aria-label="Mute drums">MUTE</button><button class="channel-btn" data-solo="drums" type="button" aria-label="Solo drums">SOLO</button></div></article>
            <article class="channel" data-stem="bass"><div class="channel-head"><div><div class="channel-id">CH 03</div><div class="channel-name">Bass</div></div><span class="channel-color"></span></div><div class="channel-controls"><div class="meter" data-meter="bass"></div><div class="fader-wrap"><input class="fader" data-volume="bass" type="range" min="0" max="120" value="100" aria-label="Bass volume"><span class="fader-value" data-value="bass">0.0 dB</span></div></div><div class="channel-bottom"><button class="channel-btn" data-mute="bass" type="button" aria-label="Mute bass">MUTE</button><button class="channel-btn" data-solo="bass" type="button" aria-label="Solo bass">SOLO</button></div></article>
            <article class="channel" data-stem="other"><div class="channel-head"><div><div class="channel-id">CH 04</div><div class="channel-name">Other</div></div><span class="channel-color"></span></div><div class="channel-controls"><div class="meter" data-meter="other"></div><div class="fader-wrap"><input class="fader" data-volume="other" type="range" min="0" max="120" value="100" aria-label="Other volume"><span class="fader-value" data-value="other">0.0 dB</span></div></div><div class="channel-bottom"><button class="channel-btn" data-mute="other" type="button" aria-label="Mute other">MUTE</button><button class="channel-btn" data-solo="other" type="button" aria-label="Solo other">SOLO</button></div></article>
          </div>
          <div class="master-row"><span class="master-label">Master</span><input class="master-slider" id="master-volume" type="range" min="0" max="120" value="100" aria-label="Master volume"><span class="master-value" id="master-value">0.0 dB</span><span class="dj-hint">Faders respond during playback · MUTE and SOLO per channel</span></div>
          <div class="dj-message" id="dj-message" role="status" aria-live="polite"></div>
          <div id="dj-audios" class="dj-audio"></div>
        </section>
        <div class="footnote"><span>01 — Choose a separated mix</span><span>02 — Ride each stem</span><span>03 — Hear the balance change live</span></div>
      </section>
    </main>
    <footer class="footer"><span>Stem / Audio Workbench</span><span>Made for listening closer</span></footer>
  </div>
  <script>
    const input=document.getElementById('f'),dropzone=document.getElementById('dropzone'),choose=document.getElementById('choose'),startButton=document.getElementById('start');
    const fileRow=document.getElementById('file-row'),fileName=document.getElementById('file-name'),fileSize=document.getElementById('file-size');
    const emptyState=document.getElementById('empty-state'),statusWrap=document.getElementById('status-wrap'),statusTitle=document.getElementById('status-title'),statusTag=document.getElementById('status-tag'),statusDetail=document.getElementById('status-detail'),progress=document.getElementById('progress'),results=document.getElementById('results');
    const maxBytes=50*1024*1024;let selectedFile=null;
    function formatSize(bytes){return bytes>=1024*1024?(bytes/1024/1024).toFixed(1)+' MB':Math.max(1,Math.round(bytes/1024))+' KB'}
    function setFile(file){
      if(!file)return;selectedFile=file;
      fileName.textContent=file.name;fileSize.textContent=formatSize(file.size);fileRow.classList.add('visible');
      emptyState.style.display='flex';statusWrap.classList.remove('visible');results.classList.remove('visible');
      startButton.disabled=file.size>maxBytes;
      statusWrap.classList.remove('visible');
      if(file.size>maxBytes){statusWrap.classList.add('visible');statusTitle.textContent='File is too large';statusTag.textContent='50 MB max';statusTag.classList.add('error');statusDetail.textContent='Choose a smaller audio file to continue.';progress.style.display='none'}
      else{statusTag.classList.remove('error');progress.style.display='block'}
    }
    choose.addEventListener('click',()=>input.click());
    input.addEventListener('change',()=>setFile(input.files[0]));
    for(const eventName of ['dragenter','dragover'])dropzone.addEventListener(eventName,event=>{event.preventDefault();dropzone.classList.add('is-over')});
    for(const eventName of ['dragleave','drop'])dropzone.addEventListener(eventName,event=>{event.preventDefault();dropzone.classList.remove('is-over')});
    dropzone.addEventListener('drop',event=>{const file=event.dataTransfer.files[0];if(file){try{input.files=event.dataTransfer.files}catch{}setFile(file)}});
    function wait(ms){return new Promise(resolve=>setTimeout(resolve,ms))}
    async function responseJson(response){const data=await response.json().catch(()=>({}));if(!response.ok)throw new Error(data.detail||'Something went wrong. Please try again.');return data}
    function showError(message){statusTitle.textContent='Separation stopped';statusTag.textContent='Check file';statusTag.classList.add('error');statusDetail.textContent=message;progress.style.display='none';statusWrap.classList.add('visible');startButton.disabled=false;startButton.querySelector('span').textContent='Try again'}
    function showResults(jobId,stems){
      const items=stems.map(stem=>`<article class="stem"><div class="stem-top"><h3>${stem}</h3><span class="result-meta">WAV · 01 track</span></div><audio controls preload="none" src="/api/jobs/${jobId}/${stem}.wav" aria-label="Preview ${stem}"></audio><a class="download" href="/api/jobs/${jobId}/${stem}.wav" download="${stem}.wav">↓ &nbsp; Download ${stem}</a></article>`).join('');
      results.innerHTML=`<p class="result-summary">Separation complete. Preview any stem or save it as a WAV file.</p><p><a class="download" href="/dj?job=${jobId}">Open this mix in DJ ↗</a></p><div class="stem-list">${items}</div>`;
      statusWrap.classList.remove('visible');emptyState.style.display='none';results.classList.add('visible');document.getElementById('output-step').textContent='Complete';startButton.disabled=false;startButton.querySelector('span').textContent='Separate another';
    }
    startButton.addEventListener('click',async()=>{
      const file=selectedFile;if(!file){statusTag.classList.remove('error');statusWrap.classList.add('visible');statusTitle.textContent='Add an audio file';statusTag.textContent='Waiting';statusDetail.textContent='Choose or drop a track to start.';return}
      startButton.disabled=true;startButton.querySelector('span').textContent='Separating…';emptyState.style.display='none';results.classList.remove('visible');statusWrap.classList.add('visible');statusTag.classList.remove('error');statusTitle.textContent='Uploading your track';statusTag.textContent='Step 1 of 2';statusDetail.textContent='Sending '+file.name+' to the separator…';progress.style.display='block';document.getElementById('output-step').textContent='In progress';
      try{
        const form=new FormData();form.append('file',file);
        const {job_id}=await responseJson(await fetch('/api/separate',{method:'POST',body:form}));
        statusTitle.textContent='Separating the mix';statusTag.textContent='Step 2 of 2';statusDetail.textContent='This can take a few minutes. You can leave this tab open while the stems are prepared.';
        while(true){await wait(2500);const job=await responseJson(await fetch('/api/jobs/'+job_id));if(job.status==='done'){showResults(job_id,job.stems);break}if(job.status==='error')throw new Error(job.error||'The separator could not process this track.')}
      }catch(error){showError(error.message||'Connection error. Please try again.')}
    });

    const isDj=location.pathname==='/dj';
    document.getElementById('separator-screen').hidden=isDj;
    document.getElementById('dj-screen').hidden=!isDj;
    document.getElementById(isDj?'nav-dj':'nav-separator').classList.add('active');
    if(isDj)initDj();

    async function initDj(){
      const picker=document.getElementById('job-select'),message=document.getElementById('dj-message');
      const playButton=document.getElementById('dj-play'),stopButton=document.getElementById('dj-stop');
      const currentLabel=document.getElementById('dj-current'),durationLabel=document.getElementById('dj-duration');
      const canvas=document.getElementById('dj-waveform'),canvasContext=canvas.getContext('2d');
      const stems=['vocals','drums','bass','other'];
      const levels={},muted={},soloed={},channelGains={},analysers={},meterBars={};
      let context=null,master=null,trackAudios=[],duration=0,playing=false,frame=0;
      function tell(text,isError=false){message.innerHTML=text;message.classList.add('visible');message.style.borderColor=isError?'#cf4d32':'#86b99a'}
      function clearMessage(){message.textContent='';message.classList.remove('visible')}
      function timeText(seconds){if(!Number.isFinite(seconds)||seconds<0)seconds=0;const whole=Math.floor(seconds),hours=Math.floor(whole/3600),minutes=Math.floor(whole%3600/60),secs=whole%60;return hours?`${hours}:${String(minutes).padStart(2,'0')}:${String(secs).padStart(2,'0')}`:`${String(minutes).padStart(2,'0')}:${String(secs).padStart(2,'0')}`}
      function dbText(value){return value<=0?'−∞ dB':`${(20*Math.log10(value/100)).toFixed(1)} dB`}
      function sizeCanvas(){const box=canvas.getBoundingClientRect(),ratio=window.devicePixelRatio||1;canvas.width=Math.max(1,Math.round(box.width*ratio));canvas.height=Math.max(1,Math.round(box.height*ratio));canvasContext.setTransform(ratio,0,0,ratio,0,0);drawTimeline()}
      function drawTimeline(){const width=canvas.clientWidth,height=canvas.clientHeight,mid=height/2;canvasContext.clearRect(0,0,width,height);canvasContext.fillStyle='#242923';canvasContext.fillRect(0,0,width,height);canvasContext.strokeStyle='#343a33';canvasContext.lineWidth=1;canvasContext.beginPath();canvasContext.moveTo(0,mid+.5);canvasContext.lineTo(width,mid+.5);for(let i=0;i<=40;i++){const x=Math.round(i*width/40)+.5;canvasContext.moveTo(x, i%5===0?12:24);canvasContext.lineTo(x,i%5===0?height-12:height-24)}canvasContext.stroke();const ratio=duration?Math.min(1,(trackAudios[0]?.currentTime||0)/duration):0;canvasContext.fillStyle='#cf4d32';canvasContext.fillRect(0,mid-1,width*ratio,2);canvasContext.fillStyle='#ef7959';canvasContext.fillRect(Math.max(0,width*ratio-1),7,2,height-14)}
      function updateGains(){if(!context)return;const anySolo=stems.some(stem=>soloed[stem]&&!muted[stem]);for(const stem of stems){const slider=Number(document.querySelector(`[data-volume="${stem}"]`).value);levels[stem]=slider;const audible=!muted[stem]&&(!anySolo||soloed[stem]);channelGains[stem].gain.setTargetAtTime(audible?slider/100:0,context.currentTime,.025)}}
      function updateMeters(){for(const stem of stems){const analyser=analysers[stem];if(!analyser)continue;const data=new Uint8Array(analyser.frequencyBinCount);analyser.getByteFrequencyData(data);let total=0;for(const value of data)total+=value;const level=data.length?total/data.length/255:0;const lit=Math.min(meterBars[stem].length,Math.round(level*meterBars[stem].length*2.4));meterBars[stem].forEach((bar,index)=>bar.classList.toggle('lit',index>=meterBars[stem].length-lit))}}
      function tick(){if(!trackAudios.length)return;const now=Math.min(duration,Math.max(...trackAudios.map(audio=>audio.currentTime||0)));currentLabel.textContent=timeText(now);drawTimeline();if(playing){updateMeters();if(now>=duration-.04){pauseMix();currentLabel.textContent=timeText(duration);drawTimeline()}else frame=requestAnimationFrame(tick)}}
      function pauseMix(){if(!trackAudios.length)return;trackAudios.forEach(audio=>audio.pause());playing=false;playButton.innerHTML='▶ &nbsp; Play mix';cancelAnimationFrame(frame);tick()}
      function stopMix(){if(!trackAudios.length)return;trackAudios.forEach(audio=>{audio.pause();audio.currentTime=0});playing=false;playButton.innerHTML='▶ &nbsp; Play mix';currentLabel.textContent='00:00';drawTimeline();cancelAnimationFrame(frame);updateMeters()}
      async function playMix(){if(!trackAudios.length)return;try{if(!context)await setupAudioGraph();await context.resume();trackAudios.forEach(audio=>{if(Math.abs(audio.currentTime-(trackAudios[0].currentTime||0))>.08)audio.currentTime=trackAudios[0].currentTime||0});await Promise.all(trackAudios.map(audio=>audio.play()));playing=true;playButton.innerHTML='Ⅱ &nbsp; Pause mix';cancelAnimationFrame(frame);tick()}catch(error){tell('Playback could not start. Click play again or choose another mix.',true)}}
      async function setupAudioGraph(){const AudioContextClass=window.AudioContext||window.webkitAudioContext;if(!AudioContextClass)throw new Error('Web Audio is unavailable in this browser.');context=new AudioContextClass();master=context.createGain();master.gain.value=Number(document.getElementById('master-volume').value)/100;master.connect(context.destination);for(const stem of stems){const audio=trackAudios[stems.indexOf(stem)],source=context.createMediaElementSource(audio),gain=context.createGain(),analyser=context.createAnalyser();analyser.fftSize=256;source.connect(gain);gain.connect(analyser);analyser.connect(master);channelGains[stem]=gain;analysers[stem]=analyser}updateGains()}
      async function loadJob(jobId){
        clearMessage();stopMix();playButton.disabled=true;stopButton.disabled=true;picker.disabled=true;document.getElementById('dj-track-title').textContent='Loading separated stems…';
        if(context){await context.close();context=null}trackAudios=[];duration=0;document.getElementById('dj-audios').replaceChildren();
        try{
          const job=await responseJson(await fetch('/api/jobs/'+encodeURIComponent(jobId)));
          if(job.status!=='done')throw new Error('This mix is not ready yet. Finish separating it first.');
          const host=document.getElementById('dj-audios');
          trackAudios=stems.map(stem=>{const audio=document.createElement('audio');audio.preload='auto';audio.src=`/api/jobs/${encodeURIComponent(jobId)}/${stem}.wav`;host.appendChild(audio);return audio});
          await Promise.all(trackAudios.map(audio=>new Promise((resolve,reject)=>{if(audio.readyState>=1){resolve();return}audio.addEventListener('loadedmetadata',resolve,{once:true});audio.addEventListener('error',()=>reject(new Error('Could not load one of the audio stems.')),{once:true})})));
          duration=Math.max(...trackAudios.map(audio=>audio.duration||0));durationLabel.textContent=timeText(duration);currentLabel.textContent='00:00';
          document.getElementById('dj-track-title').textContent=job.filename||'Separated mix';
          playButton.disabled=false;stopButton.disabled=false;
          for(const stem of stems){const meter=document.querySelector(`[data-meter="${stem}"]`);meter.replaceChildren(...Array.from({length:15},()=>document.createElement('i')));meterBars[stem]=[...meter.children];muted[stem]=false;soloed[stem]=false;document.querySelector(`[data-mute="${stem}"]`).classList.remove('on');document.querySelector(`[data-solo="${stem}"]`).classList.remove('on');const slider=document.querySelector(`[data-volume="${stem}"]`);slider.value=100;document.querySelector(`[data-value="${stem}"]`).textContent='0.0 dB'}
          document.getElementById('master-volume').value=100;document.getElementById('master-value').textContent='0.0 dB';sizeCanvas();
        }catch(error){trackAudios=[];document.getElementById('dj-track-title').textContent='No mix loaded';tell(`${error.message} <a href="/">Go to Separator ↗</a>`,true);playButton.disabled=true;stopButton.disabled=true;durationLabel.textContent='00:00';drawTimeline()}
        finally{picker.disabled=false}
      }
      document.querySelectorAll('[data-volume]').forEach(slider=>slider.addEventListener('input',()=>{const stem=slider.dataset.volume;document.querySelector(`[data-value="${stem}"]`).textContent=dbText(Number(slider.value));updateGains()}));
      document.querySelectorAll('[data-mute]').forEach(button=>button.addEventListener('click',()=>{const stem=button.dataset.mute;muted[stem]=!muted[stem];button.classList.toggle('on',muted[stem]);button.setAttribute('aria-pressed',String(muted[stem]));updateGains()}));
      document.querySelectorAll('[data-solo]').forEach(button=>button.addEventListener('click',()=>{const stem=button.dataset.solo;soloed[stem]=!soloed[stem];button.classList.toggle('on',soloed[stem]);button.setAttribute('aria-pressed',String(soloed[stem]));updateGains()}));
      document.getElementById('master-volume').addEventListener('input',event=>{const value=Number(event.target.value);document.getElementById('master-value').textContent=dbText(value);if(master&&context)master.gain.setTargetAtTime(value/100,context.currentTime,.025)});
      playButton.addEventListener('click',()=>playing?pauseMix():playMix());stopButton.addEventListener('click',stopMix);
      canvas.addEventListener('click',event=>{if(!duration||!trackAudios.length)return;const box=canvas.getBoundingClientRect(),ratio=Math.max(0,Math.min(1,(event.clientX-box.left)/box.width)),time=ratio*duration;trackAudios.forEach(audio=>{audio.currentTime=time});currentLabel.textContent=timeText(time);drawTimeline()});
      window.addEventListener('resize',sizeCanvas);
      try{
        const data=await responseJson(await fetch('/api/jobs'));
        const available=data.jobs.filter(job=>job.status==='done');picker.replaceChildren();
        if(!available.length){picker.add(new Option('No separated tracks yet',''));document.getElementById('dj-track-title').textContent='Your next mix starts in Separator';tell('Separate a track first, then open it here to mix the stems. <a href="/">Go to Separator ↗</a>');return}
        available.forEach(job=>picker.add(new Option(job.filename||job.job_id,job.job_id)));
        const requested=new URLSearchParams(location.search).get('job'),selected=available.find(job=>job.job_id===requested)||available[0];picker.value=selected.job_id;
        picker.addEventListener('change',()=>{history.replaceState(null,'','/dj?job='+encodeURIComponent(picker.value));loadJob(picker.value)});
        await loadJob(selected.job_id);
      }catch(error){picker.replaceChildren(new Option('Could not load tracks',''));tell('Could not load separated tracks. Refresh and try again.',true)}
    }
  </script>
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
        audio_file = next((path for path in job_dir.iterdir() if path.is_file()), None)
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


@app.post("/api/separate")
async def start(file: UploadFile = File(...)):
    if Path(file.filename).suffix.lower() not in ALLOWED:
        raise HTTPException(400, "Please upload a WAV, MP3, FLAC, OGG or M4A file")
    data = await file.read()
    if len(data) > MAX_BYTES:
        raise HTTPException(400, "File is over the 50 MB limit")
    job_id = uuid.uuid4().hex[:12]
    job_dir = JOBS / job_id; job_dir.mkdir()
    original_name = Path(file.filename.replace("\\", "/")).name
    song = job_dir / original_name
    song.write_bytes(data)
    jobs[job_id] = {"status": "working", "filename": Path(file.filename).stem}

    def work():
        try:
            separate(song, job_dir / "stems",
                     backend=os.environ.get("AIC_BACKEND", "demucs"),
                     checkpoint=os.environ.get("AIC_CHECKPOINT") or None)
            jobs[job_id] = {"status": "done", "filename": Path(file.filename).stem, "stems": list(STEMS)}
        except Exception as exc:  # surfaced to the page, not hidden
            jobs[job_id] = {"status": "error", "error": str(exc)}

    threading.Thread(target=work, daemon=True).start()
    return {"job_id": job_id}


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
