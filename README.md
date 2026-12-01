# AIC_Project

First step: turn a song into an STFT spectrogram using Librosa.

## Setup

Use Python 3.9–3.12. From the project directory:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Create a spectrogram

```bash
python spectrogram.py "/path/to/song.wav"
```

The image is saved to `outputs/song_spectrogram.png`. WAV is recommended;
other audio formats depend on the decoders available on your system.
For MUSDB18-HQ, use a song's `mixture.wav`. Standard MUSDB18 multistream
STEMS MP4 files need to be decoded into the desired mixture first.

Optional settings:

```bash
python spectrogram.py "data/song.wav" --output outputs/my_plot.png --n-fft 2048 --hop-length 512
```

The script loads the whole song, preserves its original sample rate, and
averages stereo channels to mono. STFT analyzes overlapping Hann-windowed
sections of audio. `n_fft` sets the transform size (and window length here);
`hop_length` sets how many samples to move between sections.

The horizontal axis shows time, the vertical axis shows frequency on a log
scale, and brighter colors indicate stronger magnitudes. Colors show dB
relative to the strongest bin, with an 80 dB display range. A fully silent
file has no meaningful peak-relative contrast.

This is a visualization, not instrument separation. The STFT is a complex
matrix containing magnitude and phase; the PNG displays only magnitude and
is not a replacement for the numerical data needed to train a model.

## Turn an STFT back into audio

Every spectrogram command now saves two files: a PNG preview and a `.npz`
archive containing the complex STFT (magnitude and phase), sample rate,
original sample count, and transform settings. Keep the archive for inversion.

```bash
python spectrogram.py "data/song.wav"
python inverse_stft.py outputs/song_spectrogram.npz --output outputs/reconstructed.wav
```

Inverse STFT uses the saved settings and restores the original sample count.
The output is a floating-point mono WAV, matching the mono signal used for the
spectrogram up to floating-point error. Stereo information was averaged away
when loading the song and cannot be recovered by this pipeline.

The older PNG alone cannot faithfully reconstruct the song: it lacks phase,
absolute amplitude, and precise coefficients, and includes axes and a colorbar.
Regenerate the `.npz` from the original WAV for accurate inversion. Even a clean
numerical magnitude-only spectrogram requires phase estimation (for example,
Griffin-Lim), which gives an approximate result rather than the original audio.

## Separate a song into stems

Upload-app (easiest): 

```bash
uvicorn app:app --port 8000
```

Open http://localhost:8000, upload a song, and you get back separate
tracks for **vocals, drums, bass, and other**, each with a player and a
download link. Separation runs as a background job (a song takes minutes
on CPU).

Command line:

```bash
python separate.py "/path/to/song.wav" --output-dir outputs/song
```

The default backend is the pretrained Demucs `htdemucs` model, which
needs no training. The project also includes our own model:

- `model.py` — U-Net that predicts one sigmoid mask per stem from the
  mixture magnitude spectrogram (completed from `pytorch.py`)
- `dataset.py` / `train.py` — train it on MUSDB18-HQ:

```bash
python train.py --data /path/to/musdb18hq --epochs 30
python separate.py song.wav --backend custom --checkpoint checkpoints/best.pt
```

- `evaluate.py` — per-stem SDR against ground-truth stems
- `PLAN.md` — the full project plan, strategy, and limitations
