# AIC_Project — Plan

Goal: upload a song, return separate tracks for each instrument.
Stems (MUSDB18 standard): **vocals, drums, bass, other**. Deadline: tonight.

## Strategy for tonight
A U-Net trained from scratch cannot reach demo quality in one evening
(no confirmed GPU; MUSDB training is hours–days). So the project has
two separation paths, and both are real code:

1. **Live engine (default): pretrained Demucs `htdemucs`** — no training
   needed, good quality, stereo. This powers the upload app tonight.
2. **Our model: the U-Net in `model.py`** — completed from the original
   `pytorch.py` fragment, with `dataset.py` + `train.py` for MUSDB18-HQ
   and `--backend custom` in `separate.py`. Train it when GPU time is
   available; the app can then switch with two environment variables.

## Done before tonight
- `spectrogram.py` — song -> complex STFT (.npz, with phase) + PNG
- `inverse_stft.py` — .npz -> reconstructed mono WAV

## Built tonight
- `model.py` — U-Net: 3 encoder levels, skip connections, sigmoid masks,
  one mask per stem (4 outputs). Smoke test: `python model.py`
- `dataset.py` — MUSDB18-HQ patches (mixture mag -> 4 stem mags)
- `train.py` — L1 loss on masked magnitudes, Adam, checkpoints
  (`checkpoints/best.pt`), `--overfit-one` and `--limit` smoke modes
- `separate.py` — CLI, `--backend demucs|custom`
- `app.py` — FastAPI upload app: background job, status polling,
  one player + download per stem, 50 MB / audio-type validation
- `evaluate.py` — per-stem SDR against ground truth

## Run it
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt   # CPU-only: install CPU torch first, see requirements.txt
python separate.py 0fd2207b.wav --output-dir outputs/test   # CLI check
uvicorn app:app --port 8000                                  # http://localhost:8000
```

## Verify before demoing
1. `python model.py` — shape test passes
2. CLI separation of the sample song produces 4 non-silent, different WAVs
3. App: upload sample song -> all 4 players play, downloads work
4. If MUSDB is available: `evaluate.py` SDR per stem, report all four

## Known limitations
- Custom U-Net path is mono (inherited from the existing pipeline) and
  untrained until GPU time is available; Demucs path is stereo.
- Separation of a full song on CPU takes minutes, hence background jobs.
- Songs unlike MUSDB (genres/instruments it lacks) separate worse.

## After tonight (if time / for the report)
- Train the U-Net (GPU), report its SDR next to Demucs and a mixture-copy baseline
- Stereo custom model, longer-song chunking in the app, zip download
