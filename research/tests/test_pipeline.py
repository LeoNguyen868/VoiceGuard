"""CPU smoke tests with random weights: python tests/test_pipeline.py

By default the model is the tiny variant (same structure, ~2 M parameters), so the tests run in
seconds on a weak laptop. VG_TEST_FULL=1 uses the real 315 M architecture: it needs several GB of
RAM (three model copies in the conversion test), so run it only on the PC.
"""
import os
import subprocess
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from voiceguard.audio import SR, sliding_windows  # noqa: E402
from voiceguard.channel import CHANNELS, apply_channel  # noqa: E402
from voiceguard.detector import Detector  # noqa: E402
from voiceguard.frontend import map_fairseq_key  # noqa: E402
from voiceguard.metrics import eer  # noqa: E402
from voiceguard.model import Nes2NetXDetector, convert_original_state_dict  # noqa: E402

TINY = os.environ.get("VG_TEST_FULL") != "1"
torch.set_num_threads(2)
_MODEL = None


def model():
    global _MODEL
    if _MODEL is None:
        torch.manual_seed(0)
        _MODEL = Nes2NetXDetector(tiny=TINY).eval()
    return _MODEL


def fairseq_names(n_layers):
    """fairseq wav2vec2 (XLS-R, layer_norm_first) parameter names, written from the fairseq
    source independently of the regex mapping, plus tensors the checkpoint carries but
    features_only never uses."""
    names = []
    for i in range(7):
        names += [f"feature_extractor.conv_layers.{i}.0.weight", f"feature_extractor.conv_layers.{i}.0.bias",
                  f"feature_extractor.conv_layers.{i}.2.1.weight", f"feature_extractor.conv_layers.{i}.2.1.bias"]
    names += ["layer_norm.weight", "layer_norm.bias", "post_extract_proj.weight", "post_extract_proj.bias",
              "encoder.pos_conv.0.bias", "encoder.pos_conv.0.weight_g", "encoder.pos_conv.0.weight_v",
              "encoder.layer_norm.weight", "encoder.layer_norm.bias"]
    for i in range(n_layers):
        p = f"encoder.layers.{i}."
        for proj in ("k", "v", "q", "out"):
            names += [p + f"self_attn.{proj}_proj.weight", p + f"self_attn.{proj}_proj.bias"]
        for m in ("self_attn_layer_norm", "fc1", "fc2", "final_layer_norm"):
            names += [p + f"{m}.weight", p + f"{m}.bias"]
    unused = ["mask_emb", "quantizer.vars", "quantizer.weight_proj.weight", "quantizer.weight_proj.bias",
              "project_q.weight", "project_q.bias", "final_proj.weight", "final_proj.bias"]
    return names, unused


def test_conversion_roundtrip():
    """Build a fake authors' checkpoint from our weights under fairseq names, convert it back,
    and check that every weight lands in the right place (identical outputs)."""
    m = model()
    hf = m.ssl.model.state_dict()
    names, unused = fairseq_names(m.ssl.model.config.num_hidden_layers)
    hf_order = [k for k in hf if "masked_spec_embed" not in k]
    assert len(names) == len(hf_order), (len(names), len(hf_order))
    fake = {}
    for n in names:
        fake["ssl_model.model." + n] = hf[map_fairseq_key(n, set(hf))].clone()
    for n in unused:
        fake["ssl_model.model." + n] = torch.zeros(1)
    for k, v in m.backend.state_dict().items():
        fake["Nested_Res2Net_TDNN." + k] = v.clone()
    new_sd, skipped = convert_original_state_dict(fake, m)
    assert sorted(skipped) == sorted(unused)
    del fake
    m2 = Nes2NetXDetector(tiny=TINY).eval()
    m2.load_state_dict(new_sd, strict=True)
    x = torch.randn(1, SR * 2) * 0.1
    with torch.no_grad():
        assert torch.equal(m(x), m2(x))


def test_unknown_key_is_an_error():
    fake = {"ssl_model.model.encoder.layers.0.self_attn.rel_pos.weight": torch.zeros(1)}
    try:
        convert_original_state_dict(fake, model())
    except KeyError:
        return
    raise AssertionError("an unmapped key must raise")


def test_detector_window_and_full():
    t = np.arange(int(SR * 9.3)) / SR
    wav = (0.2 * np.sin(2 * np.pi * 180 * t) + 0.02 * np.random.default_rng(0).standard_normal(len(t))).astype(np.float32)
    det = Detector(model())
    r = det.analyze(wav, mode="window")
    assert r["n_segments"] == len(sliding_windows(len(wav), 4.0, 2.0)) == 4
    assert r["risk_level"] in ("LOW", "MEDIUM", "HIGH")
    assert det.analyze(wav, mode="full")["n_segments"] == 1
    assert det.analyze(wav)["score"] == r["score"]  # deterministic


class _LengthProbe(torch.nn.Module):
    """Stub model that records the input length it receives."""

    def __init__(self):
        super().__init__()
        self.lengths = []

    def forward(self, x):
        self.lengths.append(x.shape[-1])
        return torch.zeros(x.shape[0], 2)


def test_short_clip_is_tiled_to_window():
    """A clip shorter than one window must reach the model as a full 4 s window, like
    eval_itw.py --duration 4, so that calibrated thresholds apply to the same quantity."""
    probe = _LengthProbe()
    wav = (0.1 * np.random.default_rng(2).standard_normal(int(SR * 2.5))).astype(np.float32)
    r = Detector(probe).analyze(wav, mode="window")
    assert probe.lengths == [4 * SR], probe.lengths
    assert r["n_segments"] == 1 and r["segments"][0]["end"] == 2.5


def test_channels_keep_length():
    wav = (0.1 * np.random.default_rng(1).standard_normal(SR * 2)).astype(np.float32)
    for name in CHANNELS:
        try:
            y = apply_channel(wav, name)
        except subprocess.CalledProcessError:
            if name not in ("amrnb", "amrwb"):
                raise
            print(f"skip {name}: ffmpeg has no AMR encoder")  # dev laptop
            continue
        assert abs(len(y) - len(wav)) < 0.15 * SR, name


def test_eer_known_values():
    assert eer(np.array([1.0, 2, 3]), np.array([-1.0, -2, -3]))[0] == 0.0
    e, _ = eer(np.array([0.0, 1, 2, 3]), np.array([0.5, -1, -2, -3]))
    assert abs(e - 0.25) < 1e-9


if __name__ == "__main__":
    print("model:", "tiny (~2 M params)" if TINY else "full XLS-R 300M")
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
