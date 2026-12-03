"""Regression checks: song-level holdout and complete inference coverage."""
import tempfile
import unittest
import shutil
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf
import stempeg
import torch

from dataset import MUSDBDataset
from prepare_musdb import prepare_musdb
from separate import patch_starts, separate_custom
from train import restore_training_state, split_training_tracks


class RegressionTests(unittest.TestCase):
    def test_resume_restores_model_optimizer_epoch_and_best_loss(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "resume.pt"
            source = torch.nn.Linear(2, 1)
            source_optimizer = torch.optim.Adam(source.parameters())
            torch.save({
                "model": source.state_dict(),
                "optimizer": source_optimizer.state_dict(),
                "epoch": 7,
                "val": 0.15,
            }, path)

            model = torch.nn.Linear(2, 1)
            optimizer = torch.optim.Adam(model.parameters())
            start_epoch, best, _ = restore_training_state(model, optimizer, path, "cpu")

            self.assertEqual(start_epoch, 8)
            self.assertEqual(best, 0.15)
            for expected, actual in zip(source.parameters(), model.parameters()):
                torch.testing.assert_close(expected, actual)

    def test_regular_musdb_reports_missing_split_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "train").mkdir()
            with self.assertRaisesRegex(FileNotFoundError, r"No \.stem\.mp4 files"):
                prepare_musdb(root, root / "wav", "train")

    def test_regular_musdb_sample_is_decoded_to_training_layout(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train = root / "source" / "train"
            train.mkdir(parents=True)
            stem = train / "Sample.stem.mp4"
            shutil.copyfile(stempeg.example_stem_path(), stem)

            output = root / "wav"
            self.assertEqual(prepare_musdb(root / "source", output, "train"), 1)
            track = output / "train" / "Sample"
            for name in ("mixture", "vocals", "drums", "bass", "other"):
                path = track / f"{name}.wav"
                self.assertTrue(path.is_file(), path)
                audio, sr = sf.read(path, always_2d=True)
                self.assertEqual(sr, 44100)
                self.assertGreater(len(audio), 0)

    def test_holdout_is_disjoint_reproducible_and_train_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in range(10):
                track = root / "train" / str(name)
                track.mkdir(parents=True)
                for stem in ("mixture", "vocals", "drums", "bass", "other"):
                    sf.write(track / f"{stem}.wav", np.ones(8000, dtype='float32') * .1, 44100)
            training, validation = split_training_tracks(root)
            self.assertEqual((len(training), len(validation)), (8, 2))
            self.assertFalse(set(training) & set(validation))
            self.assertEqual(set(training + validation), set((root / "train").iterdir()))
            self.assertEqual((training, validation), split_training_tracks(root))
            # No test directory exists: validation must still work.
            ds = MUSDBDataset(root, tracks=validation, training=False, patch_frames=4)
            with patch('numpy.random.randint', side_effect=AssertionError("random validation")):
                np.testing.assert_array_equal(ds[0][0], ds[0][0])
            one = MUSDBDataset(root, tracks=training[:1])
            self.assertEqual(len(one.tracks), 1)
            self.assertEqual(len(one), 8)

    def test_all_frame_counts_have_complete_coverage(self):
        for frames in (1, 128, 255, 256, 257, 383, 384, 385, 1309):
            weights = np.zeros(frames)
            for start in patch_starts(frames):
                weights[start:start + 256] += 1
            self.assertTrue(np.all(weights > 0), frames)

    def test_custom_audio_tail_matches_constant_mask(self):
        class ConstantModel:
            def to(self, device):
                return self
            def load_state_dict(self, state):
                pass
            def eval(self):
                pass
            def __call__(self, x):
                return torch.full((1, 4, *x.shape[2:]), .5, device=x.device)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 258 STFT frames: the previous loop omitted the last two frames.
            audio = (.2 * np.sin(2 * np.pi * 440 * np.arange(257 * 512) / 44100)).astype('float32')
            source = root / 'input.wav'
            sf.write(source, audio, 44100, subtype='FLOAT')
            with patch('model.StemSeparatorUNet', ConstantModel), patch('torch.load', return_value={}):
                outputs = separate_custom(source, root / 'stems', root / 'unused.pt')
            for path in outputs.values():
                actual, sr = sf.read(path)
                self.assertEqual(sr, 44100)
                self.assertEqual(len(actual), len(audio))
                # Output uses PCM16, so allow one quantization step.
                np.testing.assert_allclose(actual, audio * .5, atol=4e-5)


if __name__ == '__main__':
    unittest.main()
