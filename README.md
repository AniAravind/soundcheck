# AIC_Project

**For educational purposes only.**

## Project team

- [Shivank Bhargava on LinkedIn](https://www.linkedin.com/in/shivank-bhar/)
- [Anirudh Aravind on LinkedIn](https://www.linkedin.com/in/anirudh-aravind08/)
- [Gabrael Ramos on LinkedIn](https://www.linkedin.com/in/gabrael-ramos/)
- [Prabhav Dasari on LinkedIn](https://www.linkedin.com/in/prabhav-dasari/)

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

Choose the separation backend in the upload form. The default is the
experimental custom U-Net checkpoint at `models/musdb18hq-epoch36.pt`; select
Demucs to use the pretrained `htdemucs` model instead. Set `AIC_CHECKPOINT`
to override the default custom checkpoint path. The project also includes
training code for the custom model:

- `model.py` — U-Net that predicts one sigmoid mask per stem from the
  mixture magnitude spectrogram (completed from `pytorch.py`)
- `dataset.py` / `train.py` — train it on MUSDB18-HQ:

```bash
python train.py --data /path/to/musdb18hq --epochs 30
python separate.py song.wav --backend custom --checkpoint checkpoints/best.pt
```

Training holds out 20% of the songs from `train/` for validation (seed 42).
The official `test/` set is reserved for final evaluation and is never used
to select checkpoints. Change the split with `--val-fraction` and `--seed`;
the exact song lists are saved to `checkpoints/split.json`. `--limit` and
`--overfit-one` restrict actual training songs while preserving that holdout.
Custom inference includes an end-aligned final patch so trailing audio frames
are processed even when the song length is not a multiple of the patch hop.

### Experimental MUSDB18-HQ checkpoint

The repository includes an inference-only U-Net checkpoint at
`models/musdb18hq-epoch36.pt`. It was continued from the prior checkpoint for a
7,200-second CPU run on 80 MUSDB18-HQ training songs, with 20 songs held out
for validation; the official test set was not used. Its best validation L1 was
0.1410 at epoch 36. This is an experimental result, not a separation-quality
benchmark.

Use it with:

```bash
python separate.py song.wav --backend custom --checkpoint models/musdb18hq-epoch36.pt
```

The checkpoint contains model weights and basic training metadata only; it
does not include optimizer state or audio. MUSDB18 tracks have individual
license terms and are available for academic use; see the
[official dataset information](https://sigsep.github.io/datasets/musdb.html).

### Use regular MUSDB18

The regular MUSDB18 download contains multistream `.stem.mp4` files instead
of individual WAV stems. Decode it to the layout used by the dataset loader:

```bash
python prepare_musdb.py "/path/to/extracted/MUSDB18"
python train.py --data musdb18-wav --epochs 30
```

The converter writes:

```text
musdb18-wav/
  train/<track>/{mixture,vocals,drums,bass,other}.wav
  test/<track>/{mixture,vocals,drums,bass,other}.wav
```

Use `--output /other/path` to choose another destination. Decoding the test
set is optional for training, but it is required for later SDR evaluation.

- `evaluate.py` — per-stem SDR against ground-truth stems
- `PLAN.md` — the full project plan, strategy, and limitations


### Short local training runs

The loader reads aligned WAV excerpts on demand instead of caching full-song
spectrograms in RAM. Training selects CUDA, Apple MPS, or CPU automatically.
Use `--max-seconds 1800` to cap training time; `best.pt` is selected only after
complete validation, and `last.pt` is also saved. Checkpoints include optimizer
state and run settings. Training from short excerpts is a prototype experiment,
not an evaluation on the full MUSDB18 benchmark.


## Soundcheck: mix songs with four sliders each

Run `uvicorn app:app --port 8000`; the upload form defaults to the custom U-Net
checkpoint, and you can switch to Demucs for each upload batch.
In Separator, select or drop up to eight songs (50 MB per file). Open `/dj` to
mix the ready songs. Each song has its own card with four sliders: vocals,
drums, bass, and other. Use Add song to bring another separated song into the
mix, or Remove to take a song out. The first song starts at 100%; additional
songs start at zero so they do not suddenly overlap at full volume.

For bass from song A with vocals from song B, turn all other sliders down to
zero. All songs share one play/pause, stop, and seek position and start from
the beginning together. Export WAV saves the mix at the current levels (up to
ten minutes), normalizing peaks above full scale to avoid clipping. There are
no clip, offset, mute, or solo controls. There is no automatic tempo or key
matching. Previously separated stems stay as they were; upload a song again
to separate it with Demucs instead of the experimental custom checkpoint.
