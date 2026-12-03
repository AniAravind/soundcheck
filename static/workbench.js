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
  $('status-wrap').classList.toggle('visible', invalid);
  if (invalid) {
    $('status-title').textContent = 'Check your selection';
    $('status-detail').textContent = 'Choose up to 8 songs, each 50 MB or smaller.';
    $('progress').style.display = 'none';
  }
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
$('start').onclick = async () => {
  if (!files.length || uploading) return;
  uploading = true;
  $('start').disabled = $('choose').disabled = $('backend').disabled = true;
  $('empty-state').style.display = 'none';
  $('status-wrap').classList.add('visible');
  $('progress').style.display = 'block';
  $('results').replaceChildren();
  $('results').classList.add('visible');
  $('status-title').textContent = 'Uploading songs';
  $('status-detail').textContent = 'Your songs will be separated one at a time.';
  try {
    const form = new FormData();
    files.forEach(file => form.append('files', file));
    form.append('backend', $('backend').value);
    const batch = await json(await fetch('/api/separate-batch', {method: 'POST', body: form}));
    const rows = batch.jobs.map(job => {
      const row = document.createElement('article'); row.className = 'stem';
      const title = document.createElement('h3'); title.textContent = job.filename;
      const state = document.createElement('p'); state.textContent = 'Queued';
      row.append(title, state); $('results').append(row);
      return {...job, state, row, finished: false};
    });
    while (rows.some(row => !row.finished)) {
      for (const row of rows.filter(row => !row.finished)) {
        const job = await json(await fetch('/api/jobs/' + row.job_id));
        const backend = job.backend === 'demucs' ? 'Demucs' : 'Custom U-Net';
        const state = job.status === 'queued' ? 'Queued' : job.status === 'working' ? 'Separating…' : job.status === 'error' ? 'Error: ' + job.error : 'Ready';
        row.state.textContent = `${state} · ${backend}`;
        if (job.status === 'done' || job.status === 'error') {
          row.finished = true;
          if (job.status === 'done') {
            const link = document.createElement('a'); link.className = 'download';
            link.href = '/dj?job=' + row.job_id; link.textContent = 'Mix these stems ↗'; row.row.append(link);
            for (const stem of stems) {
              const a = document.createElement('a'); a.className = 'download';
              a.href = `/api/jobs/${row.job_id}/${stem}.wav`; a.download = `${row.filename}_${stem}.wav`;
              a.textContent = '↓ ' + stem; a.style.marginRight = '12px'; row.row.append(a);
            }
          }
        }
      }
      $('status-title').textContent = `${rows.filter(row => row.finished).length} / ${rows.length} songs processed`;
      if (rows.some(row => !row.finished)) await wait(2000);
    }
    $('status-detail').textContent = 'Open DJ to combine stems from any ready songs. Failed songs can be retried.';
  } catch (error) {
    $('status-title').textContent = 'Upload stopped'; $('status-detail').textContent = error.message;
  } finally {
    uploading = false; $('progress').style.display = 'none'; $('choose').disabled = false; $('backend').disabled = false;
    selectFiles(files);
    $('status-wrap').classList.add('visible');
  }
};

const isDj = location.pathname === '/dj';
$('separator-screen').hidden = isDj; $('dj-screen').hidden = !isDj;
$(isDj ? 'nav-dj' : 'nav-separator').classList.add('active');
if (isDj) initMixer();

async function initMixer() {
  const context = new (window.AudioContext || window.webkitAudioContext)();
  const master = context.createGain(); master.connect(context.destination);
  const songs = new Map(); let library = [], playing = false, position = 0, began = 0, frame = 0, loading = 0, exporting = false;
  const channels = () => [...songs.values()].flatMap(song => song.channels);
  const duration = () => Math.max(0, ...channels().map(c => c.buffer?.duration || 0));
  const current = () => Math.max(0, Math.min(duration(), playing ? position + context.currentTime - began : position));
  const time = value => `${Math.floor(value / 60)}:${String(Math.floor(value % 60)).padStart(2, '0')}`;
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
  function draw() {
    const canvas = $('dj-waveform'), g = canvas.getContext('2d'), total = duration(), now = current();
    const width = canvas.width = Math.max(1, canvas.clientWidth * (devicePixelRatio || 1)); canvas.height = 100;
    g.fillStyle = '#242923'; g.fillRect(0, 0, width, 100);
    [...songs.values()].forEach((song, i) => {
      const length = Math.max(0, ...song.channels.map(c => c.buffer?.duration || 0));
      if (!total) return;
      const row = 100 / Math.max(1, songs.size);
      g.fillStyle = ['#d16a4e', '#86b99a', '#e2b15e', '#83a6c7'][i % 4];
      g.globalAlpha = song.channels.some(c => Number(c.slider.value) > 0) ? .8 : .2;
      g.fillRect(0, i * row + 3, length / total * width, Math.max(2, row - 6));
    });
    g.globalAlpha = 1; g.fillStyle = '#fff'; g.fillRect(total ? now / total * width : 0, 0, 2, 100);
    $('dj-current').textContent = time(now); $('dj-duration').textContent = time(total);
  }
  function tick() { draw(); if (playing && current() >= duration()) reset(); else if (playing) frame = requestAnimationFrame(tick); }
  async function play() {
    if (playing || loading || !duration()) return;
    try {
      await context.resume(); if (position >= duration()) position = 0;
      began = context.currentTime + .05; playing = true;
      channels().forEach(c => {
        if (!c.buffer || position >= c.buffer.duration) return;
        const source = context.createBufferSource(); source.buffer = c.buffer; source.connect(c.gain); c.source = source;
        source.start(began, position);
      });
      updateGains(); $('dj-play').textContent = 'Ⅱ Pause mix'; tick();
    } catch (error) {pause(); message('Playback failed: ' + error.message);}
  }
  function refreshPicker() {
    const picker = $('add-song-select'); picker.replaceChildren(new Option('Choose a separated song…', ''));
    library.filter(job => !songs.has(job.job_id)).forEach(job => picker.add(new Option(job.filename || job.job_id, job.job_id)));
    $('add-song').disabled = picker.options.length <= 1 || songs.size >= 8;
    $('song-count').textContent = `${songs.size} / 8 songs`;
  }
  async function addSong(id) {
    const job = library.find(j => j.job_id === id); if (!job || songs.has(id) || songs.size >= 8) return;
    reset(); const initial = songs.size === 0 ? 100 : 0;
    const card = document.createElement('article'); card.className = 'song-card';
    const heading = document.createElement('div'); heading.className = 'song-heading';
    const title = document.createElement('h2'); title.textContent = job.filename || id;
    const remove = document.createElement('button'); remove.className = 'dj-stop'; remove.textContent = 'Remove'; remove.setAttribute('aria-label', `Remove ${title.textContent}`);
    heading.append(title, remove); card.append(heading);
    const status = document.createElement('p'); status.className = 'song-status'; status.textContent = 'Loading stems…'; card.append(status);
    const grid = document.createElement('div'); grid.className = 'song-sliders'; card.append(grid);
    const song = {card, channels: []}; songs.set(id, song); $('songs').append(card);
    for (const stem of stems) {
      const label = document.createElement('label'); label.className = 'song-control'; label.dataset.stem = stem;
      const name = document.createElement('span'); name.className = 'song-stem'; name.textContent = stem;
      const value = document.createElement('output'); value.textContent = initial + '%';
      const slider = document.createElement('input'); slider.type = 'range'; slider.min = 0; slider.max = 100; slider.value = initial;
      slider.setAttribute('aria-label', `${title.textContent} ${stem} volume`); slider.disabled = true;
      label.append(name, value, slider); grid.append(label);
      const gain = context.createGain(); gain.gain.value = initial / 100; gain.connect(master);
      const channel = {stem, slider, gain, buffer: null, source: null}; song.channels.push(channel);
      slider.oninput = () => {value.textContent = slider.value + '%'; updateGains(); draw();};
    }
    remove.onclick = () => {reset(); songs.delete(id); song.channels.forEach(c => {c.gain.disconnect(); c.buffer = null;}); card.remove(); refreshPicker(); buttons(); draw();};
    loading++; buttons(); refreshPicker();
    try {
      const buffers = await Promise.all(song.channels.map(async c => {
        const r = await fetch(`/api/jobs/${id}/${c.stem}.wav`); if (!r.ok) throw new Error('Could not load ' + c.stem);
        return context.decodeAudioData(await r.arrayBuffer());
      }));
      if (!songs.has(id) || songs.get(id) !== song) return;
      song.channels.forEach((c, i) => {c.buffer = buffers[i]; c.slider.disabled = false;});
      status.textContent = 'Four stems · ' + time(buffers[0].duration);
      message('Turn down the parts you don’t want. Every song starts together.');
    } catch (error) {if (songs.get(id) === song) status.textContent = 'Could not load this song. Remove it and add it again. ' + error.message;}
    finally {loading--; buttons(); draw();}
  }
  $('add-song').onclick = () => addSong($('add-song-select').value);
  $('dj-play').onclick = () => playing ? pause() : play(); $('dj-stop').onclick = reset;
  $('master-volume').oninput = updateGains;
  $('dj-waveform').onclick = event => {
    if (loading) return;
    const box = event.target.getBoundingClientRect(), resume = playing; pause();
    position = Math.max(0, Math.min(duration(), (event.clientX - box.left) / box.width * duration()));
    if (resume) play(); else draw();
  };
  $('export-mix').onclick = async () => {
    exporting = true; buttons();
    try {
      const length = duration(); if (!length || length > 600) throw new Error('Keep the mix between 0 and 600 seconds for export.');
      message('Rendering your Soundcheck mix…');
      const offline = new OfflineAudioContext(2, Math.ceil(length * 44100), 44100);
      channels().forEach(c => {
        if (!c.buffer || Number(c.slider.value) === 0) return;
        const source = offline.createBufferSource(), gain = offline.createGain(); source.buffer = c.buffer;
        gain.gain.value = Number(c.slider.value) / 100 * Number($('master-volume').value) / 100;
        source.connect(gain); gain.connect(offline.destination); source.start(0);
      });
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
  window.addEventListener('resize', draw); draw();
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
