import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def test_load_model_uses_torch_device_argument(tmp_path):
    from encoder import inference
    from encoder.model import SpeakerEncoder

    model = SpeakerEncoder(torch.device("cpu"), torch.device("cpu"))
    weights_fpath = tmp_path / "encoder.pt"
    torch.save({"model_state": model.state_dict(), "step": 1}, weights_fpath)

    inference.load_model(weights_fpath, device=torch.device("cpu"))

    assert inference._device == torch.device("cpu")
    assert inference._model.lstm.weight_ih_l0.device == torch.device("cpu")
    embed = inference.embed_utterance(np.random.randn(2 * 16000).astype(np.float32))
    assert embed.shape == (256,)
