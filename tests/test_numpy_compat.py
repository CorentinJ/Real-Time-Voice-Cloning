import os
import sys

import numpy as np
import soundfile as sf
import torch

ROOT = os.path.dirname(os.path.dirname(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def test_griffin_lim_runs():
    from synthesizer.inference import Synthesizer

    mel = np.random.rand(Synthesizer.hparams.num_mels, 10).astype(np.float32)
    wav = Synthesizer.griffin_lim(mel)
    assert wav.ndim == 1 and len(wav) > 0


def test_encoder_loss_runs():
    from encoder.model import SpeakerEncoder

    model = SpeakerEncoder(torch.device("cpu"), torch.device("cpu"))
    embeds = torch.nn.functional.normalize(torch.randn(3, 4, 256), dim=2)
    loss, eer = model.loss(embeds)
    assert torch.isfinite(loss)
    assert 0 <= eer <= 1


def test_split_on_silences_runs(tmp_path):
    from synthesizer.hparams import hparams
    from synthesizer.preprocess import split_on_silences

    sr = hparams.sample_rate
    rng = np.random.default_rng(0)
    wav = np.concatenate([
        rng.normal(0, 0.01, sr // 2),
        rng.normal(0, 0.3, sr * 2),
        rng.normal(0, 0.01, sr),
        rng.normal(0, 0.3, sr * 2),
        rng.normal(0, 0.01, sr // 2),
    ]).astype(np.float32)
    wav_fpath = tmp_path / "utterance.wav"
    sf.write(str(wav_fpath), wav, sr)

    words = ["", "hello", "", "world", ""]
    end_times = [0.5, 2.5, 3.5, 5.5, 6.0]
    wavs, texts = split_on_silences(wav_fpath, words, end_times, hparams)

    assert texts == ["hello", "world"]
    assert all(len(w) > 0 for w in wavs)
