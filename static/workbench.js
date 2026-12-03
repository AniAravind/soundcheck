const $ = id => document.getElementById(id);
const stems = ['vocals', 'drums', 'bass', 'other'];
const wait = ms => new Promise(resolve => setTimeout(resolve, ms));
async function json(response) {
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(data.detail || 'Request failed. Please try again.');
  return data;
}

// Multiple files use one queue; separation is serialized on the server.
let files = [], uploading = false;
function selectFiles(list) {
  if (uploading) return;
  files = Array.from(list);
  $('file-name').textContent = files.map(f => f.name).join(', ');
  $('file-size').textContent = `${files.length} song${files.length === 1 ? '' : 's'}`;
  $('file-row').classList.toggle('visible', files.length > 0);
  const invalid = files.length > 8 || files.some(f => f.size > 50 * 1024 * 1024);
  $('start').disabled = !files.length || invalid;
  if (invalid) {
    $('status-wrap').classList.add('visible');
    $('status-tag').textContent = 'Check';
    $('status-title').textContent = 'Check your selection';
    $('status-detail').textContent = 'Choose up to 8 songs, each 50 MB or smaller.';
    $('progress').style.display = 'none';
  } else summarize();
}
$('choose').onclick = () => $('f').click();
$('f').onchange = () => selectFiles($('f').files);
for (const type of ['dragenter', 'dragover', 'dragleave', 'drop']) {
  $('dropzone').addEventListener(type, event => {
    event.preventDefault();
    $('dropzone').classList.toggle('is-over', type === 'dragenter' || type === 'dragover');
    if (type === 'drop') selectFiles(event.dataTransfer.files);
  });
}
// The song list is rebuilt from the server whenever this page opens, so songs survive
// visiting the DJ page (or reloading) and songs still separating keep updating.
const rows = new Map();
let polling = false;
function showResults() {
  $('empty-state').style.display = 'none';
  $('results').classList.add('visible');
}
function jobRow(job, newest = false) {
  let row = rows.get(job.job_id);
  if (!row) {
    const el = document.createElement('article'); el.className = 'stem';
    const title = document.createElement('h3'); title.textContent = job.filename || job.job_id;
    const state = document.createElement('p'); state.textContent = 'Checking…';
    el.append(title, state);
    if (newest) $('results').prepend(el); else $('results').append(el);
    row = {job_id: job.job_id, filename: job.filename || job.job_id, el, state, finished: false, linked: false};
    rows.set(job.job_id, row);
  }
  return row;
}
function updateRow(row, job) {
  const backend = job.backend === 'demucs' ? ' · Demucs' : job.backend === 'custom' ? ' · Custom U-Net' : '';
  const state = job.status === 'queued' ? 'Queued' : job.status === 'working' ? 'Separating…' : job.status === 'error' ? 'Error: ' + (job.error || 'separation failed') : 'Ready';
  row.state.textContent = state + backend;
  row.finished = job.status === 'done' || job.status === 'error';
  if (job.status === 'done' && !row.linked) {
    row.linked = true;
    const link = document.createElement('a'); link.className = 'download';
    link.href = '/dj?job=' + row.job_id; link.textContent = 'Mix these stems ↗'; row.el.append(link);
    for (const stem of stems) {
      const a = document.createElement('a'); a.className = 'download';
      a.href = `/api/jobs/${row.job_id}/${stem}.wav`; a.download = `${row.filename}_${stem}.wav`;
      a.textContent = '↓ ' + stem; a.style.marginRight = '12px'; row.el.append(a);
    }
  }
}
function summarize() {
  if (uploading) return;
  const all = [...rows.values()], left = all.filter(row => !row.finished).length;
  $('status-wrap').classList.toggle('visible', all.length > 0);
  $('progress').style.display = left ? 'block' : 'none';
  $('status-tag').textContent = left ? 'Working' : 'Done';
  $('status-title').textContent = left ? `${all.length - left} / ${all.length} songs processed` : 'Your songs are ready';
  $('status-detail').textContent = left
    ? 'Songs are separated one at a time. You can open DJ and come back; this list stays.'
    : 'Open DJ to combine stems from any ready songs. Failed songs can be retried.';
}
async function pollRows() {
  if (polling) return;
  polling = true;
  try {
    while ([...rows.values()].some(row => !row.finished)) {
      for (const row of [...rows.values()].filter(row => !row.finished)) {
        try {
          const response = await fetch('/api/jobs/' + row.job_id);
          if (response.status === 404) {  // e.g. the server restarted mid-separation
            row.state.textContent = 'Interrupted · upload this song again'; row.finished = true; continue;
          }
          updateRow(row, await json(response));
        } catch (error) { row.state.textContent = 'Could not check this song: ' + error.message; }
      }
      summarize();
      if ([...rows.values()].some(row => !row.finished)) await wait(2000);
    }
  } finally { polling = false; summarize(); }
}
async function loadSongs() {
  try {
    const {jobs} = await json(await fetch('/api/jobs'));  // newest first
    if (!jobs.length) return;
    showResults();
    for (const job of jobs) {
      const row = jobRow(job);
      if (job.status === 'done') updateRow(row, job);  // others get full status (incl. errors) from polling
    }
    summarize(); pollRows();
  } catch (error) {
    $('status-wrap').classList.add('visible'); $('progress').style.display = 'none';
    $('status-title').textContent = 'Could not load your songs'; $('status-detail').textContent = error.message;
  }
}
$('start').onclick = async () => {
  if (!files.length || uploading) return;
  uploading = true;
  $('start').disabled = $('choose').disabled = $('backend').disabled = true;
  showResults();
  $('status-wrap').classList.add('visible');
  $('progress').style.display = 'block';
  $('status-tag').textContent = 'Uploading';
  $('status-title').textContent = 'Uploading songs';
  $('status-detail').textContent = 'Your songs will be separated one at a time.';
  try {
    const form = new FormData();
    files.forEach(file => form.append('files', file));
    form.append('backend', $('backend').value);
    const batch = await json(await fetch('/api/separate-batch', {method: 'POST', body: form}));
    // Newest at the top, keeping the batch in the order it was chosen.
    [...batch.jobs].reverse().forEach(job => updateRow(jobRow(job, true), {...job, status: 'queued'}));
    uploading = false; selectFiles(files); pollRows();
  } catch (error) {
    uploading = false; selectFiles(files);
    $('status-wrap').classList.add('visible'); $('progress').style.display = 'none'; $('status-tag').textContent = 'Stopped';
    $('status-title').textContent = 'Upload stopped'; $('status-detail').textContent = error.message;
  } finally {
    $('choose').disabled = false; $('backend').disabled = false;
  }
};

const isDj = location.pathname === '/dj';
$('separator-screen').hidden = isDj; $('dj-screen').hidden = !isDj;
$(isDj ? 'nav-dj' : 'nav-separator').classList.add('active');
if (isDj) initMixer(); else loadSongs();

// One colour per song, used on its timeline clip, timeline label and song card.
const songColors = ['#e07a5f', '#7aa6d8', '#f2cc8f', '#81b29a', '#c38fd6', '#5fc4c0', '#e39ab8', '#b8c26a'];
const PEAK_BINS = 1500, MIN_CLIP = 0.5, SNAP_PX = 8;

async function initMixer() {
  const context = new (window.AudioContext || window.webkitAudioContext)();
  const master = context.createGain(); master.connect(context.destination);
  // Each song: offset = where it starts on the mix timeline; trimIn/trimOut = the part of the song that plays.
  const songs = new Map();
  let library = [], playing = false, position = 0, began = 0, frame = 0, loading = 0, exporting = false, view = 30, drag = null;
  const channels = () => [...songs.values()].flatMap(song => song.channels);
  const ready = () => [...songs.values()].filter(song => song.length);
  const clipLength = song => song.trimOut - song.trimIn;
  const songEnd = song => song.offset + clipLength(song);
  const duration = () => Math.max(0, ...ready().map(songEnd));
  const current = () => Math.max(0, Math.min(duration(), playing ? position + context.currentTime - began : position));
  const clamp = (value, low, high) => Math.max(low, Math.min(high, value));
  const time = value => `${Math.floor(value / 60)}:${String(Math.floor(value % 60)).padStart(2, '0')}`;
  const precise = value => {
    const tenths = Math.round(value * 10), minutes = Math.floor(tenths / 600);
    return `${minutes}:${((tenths - minutes * 600) / 10).toFixed(1).padStart(4, '0')}`;
  };
  const parseTime = text => {
    const match = String(text).trim().match(/^(?:(\d+):)?(\d+(?:\.\d*)?)$/);
    return match ? Number(match[1] || 0) * 60 + Number(match[2]) : NaN;
  };
  function message(text) { $('dj-message').textContent = text; $('dj-message').classList.add('visible'); }
  function buttons() { $('dj-play').disabled = $('dj-stop').disabled = loading > 0 || !duration(); $('export-mix').disabled = exporting || loading > 0 || !duration(); }
  function updateGains() {
    channels().forEach(c => c.gain.gain.setTargetAtTime(Number(c.slider.value) / 100, context.currentTime, .02));
    master.gain.setTargetAtTime(Number($('master-volume').value) / 100, context.currentTime, .02);
    $('master-value').textContent = `${$('master-volume').value}%`;
  }
  function stopSources() {
    channels().forEach(c => { if (c.source) { c.source.stop(); c.source.disconnect(); c.source = null; } });
    cancelAnimationFrame(frame);
  }
  function pause() { position = current(); playing = false; stopSources(); $('dj-play').textContent = '▶ Play mix'; draw(); }
  function reset() { pause(); position = 0; draw(); }
  // Apply a timing change; if the mix is playing, restart it from the same spot so the change is heard.
  function replay(change) { const resume = playing; if (resume) pause(); change(); fitView(); layoutAll(); if (resume) play(); }

  // ---- Timeline drawing ----
  function fitView() {
    // Leave some room past the last song so clips can be dragged later; the view refits after each drop.
    const end = duration();
    view = Math.max(30, end * 1.15, end + 10);
  }
  function renderRuler() {
    const width = $('tl-tracks').clientWidth, ruler = $('tl-ruler'); ruler.replaceChildren();
    if (!width) return;
    const step = [1, 2, 5, 10, 15, 30, 60, 120, 300, 600].find(s => s / view * width >= 64) || 600;
    for (let t = 0; t < view; t += step) {
      const tick = document.createElement('span'); tick.className = 'tl-tick';
      tick.style.left = t / view * 100 + '%'; tick.textContent = time(t); ruler.append(tick);
    }
  }
  function drawWave(song) {
    const canvas = song.wave, ratio = devicePixelRatio || 1;
    const w = canvas.width = Math.max(1, Math.round(canvas.clientWidth * ratio)), h = canvas.height = Math.max(1, Math.round(canvas.clientHeight * ratio));
    const g = canvas.getContext('2d'); g.clearRect(0, 0, w, h);
    if (!song.peaks) return;
    // The waveform reflects the stem sliders, so muted stems disappear from the shape.
    const gains = song.channels.map(c => Number(c.slider.value) / 100);
    const a = song.trimIn / song.length * PEAK_BINS, b = song.trimOut / song.length * PEAK_BINS;
    g.fillStyle = 'rgba(20, 22, 19, .55)';
    for (let x = 0; x < w; x++) {
      const i0 = Math.floor(a + (b - a) * x / w), i1 = Math.max(i0 + 1, Math.floor(a + (b - a) * (x + 1) / w));
      let peak = 0;
      for (let i = i0; i < i1 && i < PEAK_BINS; i++) {
        let v = 0; song.peaks.forEach((p, s) => { v += p[i] * gains[s]; }); peak = Math.max(peak, v);
      }
      const bar = Math.min(1, peak) * h / 2; g.fillRect(x, h / 2 - bar, 1, Math.max(1, bar * 2));
    }
  }
  function layout(song) {
    if (!song.length) return;
    song.clip.hidden = false;
    song.clip.style.left = song.offset / view * 100 + '%';
    song.clip.style.width = clipLength(song) / view * 100 + '%';
    song.clip.classList.toggle('muted', !song.channels.some(c => Number(c.slider.value) > 0));
    song.clip.setAttribute('aria-label', `${song.name}, plays ${precise(song.offset)} to ${precise(songEnd(song))} on the mix. Arrow keys move it.`);
    // Copies are named at the start of the line so long titles can't hide which copy this is.
    song.range.textContent = (song.copy > 1 ? `Copy ${song.copy} · ` : '') + `${precise(song.offset)} – ${precise(songEnd(song))}`;
    song.inputs.offset.value = precise(song.offset);
    song.inputs.trimIn.value = precise(song.trimIn);
    song.inputs.trimOut.value = precise(song.trimOut);
    drawWave(song);
  }
  function layoutAll() {
    $('tl-empty').hidden = $('tl-label-empty').hidden = songs.size > 0;
    $('tl-playhead').hidden = !ready().length;
    renderRuler(); songs.forEach(layout); draw(); buttons();
  }
  function draw() {
    const total = duration(), now = current();
    $('tl-playhead').style.left = now / view * 100 + '%';
    $('dj-current').textContent = time(now); $('dj-duration').textContent = time(total);
  }
  function tick() { draw(); if (playing && current() >= duration()) reset(); else if (playing) frame = requestAnimationFrame(tick); }

  // ---- Playback: every song is scheduled at its own place on the timeline ----
  async function play() {
    if (playing || loading || !duration()) return;
    try {
      await context.resume(); if (position >= duration()) position = 0;
      began = context.currentTime + .05; playing = true;
      ready().forEach(song => {
        if (position >= songEnd(song)) return;
        const delay = Math.max(0, song.offset - position);
        const from = song.trimIn + Math.max(0, position - song.offset);
        song.channels.forEach(c => {
          const source = context.createBufferSource(); source.buffer = c.buffer; source.connect(c.gain); c.source = source;
          source.start(began + delay, from, song.trimOut - from);
        });
      });
      updateGains(); $('dj-play').textContent = 'Ⅱ Pause mix'; tick();
    } catch (error) {pause(); message('Playback failed: ' + error.message);}
  }

  // ---- Dragging clips (move) and their edges (trim) ----
  const timeAt = clientX => { const box = $('tl-tracks').getBoundingClientRect(); return (clientX - box.left) / box.width * view; };
  const snapPoints = song => [0, position, ...ready().filter(s => s !== song).flatMap(s => [s.offset, songEnd(s)])];
  function snapDelta(times, points, limit) {
    let best = null;
    for (const t of times) for (const p of points) if (Math.abs(p - t) <= limit && (best === null || Math.abs(p - t) < Math.abs(best))) best = p - t;
    return best ?? 0;
  }
  function startDrag(event, song, mode) {
    if (loading || event.button !== 0 || !song.length) return;
    event.preventDefault(); event.stopPropagation(); song.clip.focus();
    const resume = playing; if (playing) pause();
    drag = {song, mode, x: event.clientX, moved: false, resume, offset: song.offset, trimIn: song.trimIn, trimOut: song.trimOut,
            pps: $('tl-tracks').clientWidth / view, handle: event.currentTarget};
    event.currentTarget.setPointerCapture(event.pointerId);
    song.clip.classList.add('dragging'); if (mode !== 'move') event.currentTarget.classList.add('active');
  }
  function moveDrag(event) {
    if (!drag) return;
    if (Math.abs(event.clientX - drag.x) > 3) drag.moved = true;
    if (!drag.moved) return;
    const s = drag.song, dt = (event.clientX - drag.x) / drag.pps, points = snapPoints(s), limit = SNAP_PX / drag.pps;
    const length = drag.trimOut - drag.trimIn;
    if (drag.mode === 'move') {
      let start = Math.max(0, drag.offset + dt);
      start += snapDelta([start, start + length], points, limit);
      s.offset = Math.max(0, start);
    } else if (drag.mode === 'in') {
      // Trimming the front keeps the rest of the song where it was on the timeline.
      const low = -Math.min(drag.trimIn, drag.offset), high = length - MIN_CLIP;
      let edge = drag.offset + clamp(dt, low, high);
      edge += snapDelta([edge], points, limit);
      const d = clamp(edge - drag.offset, low, high);
      s.trimIn = drag.trimIn + d; s.offset = drag.offset + d;
    } else {
      let edge = drag.offset + length + dt;
      edge += snapDelta([edge], points, limit);
      s.trimOut = clamp(drag.trimIn + edge - drag.offset, drag.trimIn + MIN_CLIP, s.length);
    }
    layout(s); draw();
  }
  function endDrag(event) {
    if (!drag) return;
    const {song, moved, resume, mode, handle} = drag; drag = null;
    song.clip.classList.remove('dragging'); handle.classList.remove('active');
    if (!moved && mode === 'move') position = clamp(timeAt(event.clientX), 0, duration());  // a plain click seeks
    fitView(); layoutAll();
    if (resume) play();
  }
  window.addEventListener('pointermove', moveDrag);
  window.addEventListener('pointerup', endDrag);
  window.addEventListener('pointercancel', endDrag);
  $('tl-tracks').addEventListener('click', event => {
    if (loading || event.target.closest('.tl-clip') || !duration()) return;
    replay(() => { position = clamp(timeAt(event.clientX), 0, duration()); });
  });

  function refreshPicker() {
    const picker = $('add-song-select'); picker.replaceChildren(new Option('Choose a separated song…', ''));
    // The same song can be added more than once, e.g. to repeat a chorus later in the mix.
    library.forEach(job => picker.add(new Option(job.filename || job.job_id, job.job_id)));
    $('add-song').disabled = picker.options.length <= 1 || songs.size >= 8;
    $('song-count').textContent = `${songs.size} / 8 songs`;
  }
  function computePeaks(buffers) {
    const peaks = buffers.map(buffer => {
      const bins = new Float32Array(PEAK_BINS);
      for (let ch = 0; ch < buffer.numberOfChannels; ch++) {
        const data = buffer.getChannelData(ch), scale = PEAK_BINS / data.length;
        for (let i = 0; i < data.length; i++) { const v = Math.abs(data[i]), b = Math.floor(i * scale); if (v > bins[b]) bins[b] = v; }
      }
      return bins;
    });
    let loudest = 0;
    for (let i = 0; i < PEAK_BINS; i++) loudest = Math.max(loudest, peaks.reduce((sum, p) => sum + p[i], 0));
    if (loudest > 0) peaks.forEach(p => p.forEach((v, i) => { p[i] = v / loudest; }));
    return peaks;
  }
  function timingField(label, title) {
    const wrap = document.createElement('label'); wrap.textContent = label;
    const input = document.createElement('input'); input.type = 'text'; input.inputMode = 'decimal'; input.disabled = true;
    input.setAttribute('aria-label', title); input.placeholder = '0:00.0';
    wrap.append(input); return [wrap, input];
  }
  // Decoded stems and waveform peaks are shared by every copy of a song on the timeline.
  const decoded = new Map();
  function loadStems(jobId) {
    if (!decoded.has(jobId)) {
      const pending = Promise.all(stems.map(async stem => {
        const r = await fetch(`/api/jobs/${jobId}/${stem}.wav`); if (!r.ok) throw new Error('Could not load ' + stem);
        return context.decodeAudioData(await r.arrayBuffer());
      })).then(buffers => ({buffers, peaks: computePeaks(buffers)}));
      pending.catch(() => decoded.delete(jobId));
      decoded.set(jobId, pending);
    }
    return decoded.get(jobId);
  }
  let nextKey = 0;
  async function addSong(jobId) {
    const job = library.find(j => j.job_id === jobId); if (!job || songs.size >= 8) return;
    const id = `${jobId}#${++nextKey}`;
    const copy = 1 + [...songs.values()].filter(s => s.jobId === jobId).reduce((n, s) => Math.max(n, s.copy), 0);
    reset(); const initial = 100;  // every song starts with all four stems at full volume
    const used = new Set([...songs.values()].map(s => s.color));
    const color = songColors.find(c => !used.has(c)) || songColors[songs.size % songColors.length];
    const name = (job.filename || jobId) + (copy > 1 ? ` (${copy})` : '');
    const card = document.createElement('article'); card.className = 'song-card'; card.style.setProperty('--song', color);
    const heading = document.createElement('div'); heading.className = 'song-heading';
    const title = document.createElement('h2'); const swatch = document.createElement('span'); swatch.className = 'song-swatch';
    title.append(swatch, name);
    const remove = document.createElement('button'); remove.className = 'dj-stop'; remove.textContent = 'Remove'; remove.setAttribute('aria-label', `Remove ${name}`);
    heading.append(title, remove); card.append(heading);
    const status = document.createElement('p'); status.className = 'song-status'; status.textContent = 'Loading stems…'; card.append(status);

    // Timing controls: where the song sits on the mix, and which part of it plays.
    const timing = document.createElement('div'); timing.className = 'song-timing';
    const [offsetWrap, offset] = timingField('Starts at', `${name} start time on the mix`);
    const [inWrap, trimIn] = timingField('Play from', `${name} trim start, time within the song`);
    const [outWrap, trimOut] = timingField('Play to', `${name} trim end, time within the song`);
    const after = document.createElement('button'); after.className = 'dj-stop'; after.type = 'button'; after.textContent = 'Place after previous song'; after.disabled = true;
    const untrim = document.createElement('button'); untrim.className = 'dj-stop'; untrim.type = 'button'; untrim.textContent = 'Reset trim'; untrim.disabled = true;
    timing.append(offsetWrap, inWrap, outWrap, after, untrim); card.append(timing);

    const grid = document.createElement('div'); grid.className = 'song-sliders'; card.append(grid);

    // Timeline row: a label on the left and a draggable clip on the right, both in the song's colour.
    const label = document.createElement('div'); label.className = 'tl-label'; label.style.setProperty('--song', color); label.title = name;
    const labelName = document.createElement('strong'); labelName.textContent = name;
    const range = document.createElement('span'); range.textContent = 'Loading…'; label.append(labelName, range);
    const lane = document.createElement('div'); lane.className = 'tl-lane';
    const clip = document.createElement('div'); clip.className = 'tl-clip'; clip.tabIndex = 0; clip.hidden = true; clip.style.setProperty('--song', color);
    const clipName = document.createElement('span'); clipName.className = 'tl-name'; clipName.textContent = (copy > 1 ? `Copy ${copy} · ` : '') + (job.filename || jobId);
    const wave = document.createElement('canvas');
    const handleIn = document.createElement('span'); handleIn.className = 'tl-handle in'; handleIn.title = 'Drag to trim the start';
    const handleOut = document.createElement('span'); handleOut.className = 'tl-handle out'; handleOut.title = 'Drag to trim the end';
    clip.append(wave, clipName, handleIn, handleOut); lane.append(clip);
    $('tl-labels').append(label); $('tl-tracks').insertBefore(lane, $('tl-playhead'));

    const song = {jobId, copy, name, color, card, label, lane, clip, wave, range, inputs: {offset, trimIn, trimOut}, channels: [], length: 0, offset: 0, trimIn: 0, trimOut: 0, peaks: null};
    songs.set(id, song); $('songs').append(card);
    for (const stem of stems) {
      const control = document.createElement('label'); control.className = 'song-control'; control.dataset.stem = stem;
      const stemName = document.createElement('span'); stemName.className = 'song-stem'; stemName.textContent = stem;
      const value = document.createElement('output'); value.textContent = initial + '%';
      const slider = document.createElement('input'); slider.type = 'range'; slider.min = 0; slider.max = 100; slider.value = initial;
      slider.setAttribute('aria-label', `${name} ${stem} volume`); slider.disabled = true;
      control.append(stemName, value, slider); grid.append(control);
      const gain = context.createGain(); gain.gain.value = initial / 100; gain.connect(master);
      const channel = {stem, slider, gain, buffer: null, source: null}; song.channels.push(channel);
      slider.oninput = () => {value.textContent = slider.value + '%'; updateGains(); layout(song);};
    }

    clip.addEventListener('pointerdown', event => startDrag(event, song, 'move'));
    handleIn.addEventListener('pointerdown', event => startDrag(event, song, 'in'));
    handleOut.addEventListener('pointerdown', event => startDrag(event, song, 'out'));
    clip.addEventListener('keydown', event => {
      if (!song.length || loading || (event.key !== 'ArrowLeft' && event.key !== 'ArrowRight')) return;
      event.preventDefault();
      const step = (event.shiftKey ? 1 : 0.1) * (event.key === 'ArrowLeft' ? -1 : 1);
      replay(() => { song.offset = Math.max(0, song.offset + step); });
    });
    const applyTiming = () => {
      const values = [offset, trimIn, trimOut].map(input => parseTime(input.value));
      if (values.some(Number.isNaN)) { message('Type times as minutes:seconds, like 1:30.5, or as seconds, like 90.5.'); layout(song); return; }
      replay(() => {
        song.trimIn = clamp(values[1], 0, song.length - MIN_CLIP);
        song.trimOut = clamp(values[2], song.trimIn + MIN_CLIP, song.length);
        song.offset = Math.max(0, values[0]);
      });
    };
    [offset, trimIn, trimOut].forEach(input => {
      input.addEventListener('change', applyTiming);
      input.addEventListener('keydown', event => { if (event.key === 'Enter') input.blur(); });
    });
    after.onclick = () => {
      const order = ready(), previous = order[order.indexOf(song) - 1];
      replay(() => { song.offset = previous ? songEnd(previous) : 0; });
    };
    untrim.onclick = () => replay(() => { song.offset = Math.max(0, song.offset - song.trimIn); song.trimIn = 0; song.trimOut = song.length; });
    remove.onclick = () => {
      reset(); songs.delete(id); song.channels.forEach(c => {c.gain.disconnect(); c.buffer = null;});
      if (![...songs.values()].some(s => s.jobId === jobId)) decoded.delete(jobId);  // free memory once no copy is left
      card.remove(); label.remove(); lane.remove(); refreshPicker(); fitView(); layoutAll();
    };
    loading++; buttons(); refreshPicker(); layoutAll();
    try {
      const {buffers, peaks} = await loadStems(jobId);
      if (!songs.has(id) || songs.get(id) !== song) return;
      song.channels.forEach((c, i) => {c.buffer = buffers[i]; c.slider.disabled = false;});
      song.length = song.trimOut = Math.max(...buffers.map(b => b.duration));
      song.peaks = peaks;
      [offset, trimIn, trimOut, after, untrim].forEach(el => { el.disabled = false; });
      status.textContent = 'Four stems · ' + precise(song.length) + ' long';
      message('Drag songs on the timeline to choose when they play, and drag a song’s edges to trim it. New songs start at 0:00.');
    } catch (error) {
      if (songs.get(id) === song) { status.textContent = 'Could not load this song. Remove it and add it again. ' + error.message; range.textContent = 'Failed to load'; }
    } finally {loading--; fitView(); layoutAll();}
  }
  $('add-song').onclick = () => addSong($('add-song-select').value);
  $('dj-play').onclick = () => playing ? pause() : play(); $('dj-stop').onclick = reset;
  $('master-volume').oninput = updateGains;
  $('export-mix').onclick = async () => {
    exporting = true; buttons();
    try {
      const length = duration(); if (!length || length > 600) throw new Error('Keep the mix between 0 and 600 seconds for export.');
      message('Rendering your Soundcheck mix…');
      const offline = new OfflineAudioContext(2, Math.ceil(length * 44100), 44100);
      ready().forEach(song => song.channels.forEach(c => {
        if (!c.buffer || Number(c.slider.value) === 0) return;
        const source = offline.createBufferSource(), gain = offline.createGain(); source.buffer = c.buffer;
        gain.gain.value = Number(c.slider.value) / 100 * Number($('master-volume').value) / 100;
        source.connect(gain); gain.connect(offline.destination);
        source.start(song.offset, song.trimIn, clipLength(song));
      }));
      const buffer = await offline.startRendering(), url = URL.createObjectURL(encodeWav(buffer));
      const link = document.createElement('a'); link.href = url; link.download = 'soundcheck-mix.wav'; link.click();
      setTimeout(() => URL.revokeObjectURL(url), 60000);
      message('Mix exported. Peaks above full scale were normalized to prevent clipping.');
    } catch (error) {message('Export failed: ' + error.message);} finally {exporting = false; buttons();}
  };
  try {
    library = (await json(await fetch('/api/jobs'))).jobs.filter(job => job.status === 'done'); refreshPicker();
    const query = new URLSearchParams(location.search), requested = (query.get('jobs') || query.get('job') || '').split(',');
    const selected = library.filter(job => requested.includes(job.job_id));
    const initial = selected.length ? selected : library.slice(0, 2);
    if (!library.length) message('Separate songs first, then come back to mix them.');
    // Sequential loading keeps decode memory and defaults predictable.
    for (const job of initial.slice(0, 8)) await addSong(job.job_id);
  } catch (error) {message('Could not load songs: ' + error.message);}
  window.addEventListener('resize', layoutAll); layoutAll();
}

function encodeWav(buffer) {
  const channels = buffer.numberOfChannels, length = buffer.length, data = new ArrayBuffer(44 + length * channels * 2), view = new DataView(data);
  const text = (offset, value) => [...value].forEach((char, i) => view.setUint8(offset + i, char.charCodeAt(0)));
  text(0, 'RIFF'); view.setUint32(4, data.byteLength - 8, true); text(8, 'WAVE'); text(12, 'fmt ');
  view.setUint32(16, 16, true); view.setUint16(20, 1, true); view.setUint16(22, channels, true);
  view.setUint32(24, buffer.sampleRate, true); view.setUint32(28, buffer.sampleRate * channels * 2, true); view.setUint16(32, channels * 2, true); view.setUint16(34, 16, true);
  text(36, 'data'); view.setUint32(40, length * channels * 2, true);
  const arrays = Array.from({length: channels}, (_, i) => buffer.getChannelData(i));
  let peak = 1; for (const array of arrays) for (const value of array) peak = Math.max(peak, Math.abs(value));
  let offset = 44; for (let i = 0; i < length; i++) for (let c = 0; c < channels; c++) {const value = Math.max(-1, Math.min(1, arrays[c][i] / peak)); view.setInt16(offset, Math.round(value * (value < 0 ? 32768 : 32767)), true); offset += 2;}
  return new Blob([data], {type: 'audio/wav'});
}
