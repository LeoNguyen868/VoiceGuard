"""Was the encoder of a VoiceGuard checkpoint fine-tuned? Compare it with the pretrained XLS-R weights.

Loads the encoder of --ckpt (VoiceGuard format) and the pretrained fairseq checkpoint (--pretrained,
e.g. xlsr2_300m.pt), maps the fairseq names to transformers names with the same rules as the
checkpoint conversion, and reports the relative difference ||a - b|| / ||b|| per component: CNN
feature encoder, feature projection, positional convolution, each Transformer layer, final layer
norm. Identical weights give 0; a fine-tuned encoder gives clearly non-zero values.

  python scripts/compare_encoder.py --ckpt ckpt/nes2netx_itw_vg.pt --pretrained xlsr2_300m.pt --out results/encoder_vs_pretrained.json
"""
import argparse
import json
import os
import re
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from voiceguard.frontend import map_fairseq_to_hf  # noqa: E402
from voiceguard.model import load_detector  # noqa: E402


def group_of(key):
    m = re.match(r"encoder\.layers\.(\d+)\.", key)
    if m:
        return f"layer {int(m.group(1)) + 1:02d}"
    for prefix, name in (("feature_extractor.", "cnn"), ("feature_projection.", "feature projection"),
                         ("encoder.pos_conv_embed.", "positional conv"), ("encoder.layer_norm.", "final layer norm")):
        if key.startswith(prefix):
            return name
    return "other"


def relative_diffs(a, b):
    """{group: max relative difference over its tensors} for the keys present in both state dicts."""
    out = {}
    for k in sorted(set(a) & set(b)):
        if not a[k].is_floating_point():
            continue
        d = ((a[k].float() - b[k].float()).norm() / b[k].float().norm().clamp_min(1e-12)).item()
        g = group_of(k)
        out[g] = max(out.get(g, 0.0), d)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="VoiceGuard checkpoint")
    ap.add_argument("--pretrained", required=True, help="pretrained fairseq XLS-R checkpoint")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    model, _ = load_detector(args.ckpt, "cpu")
    ours = model.ssl.model.state_dict()
    raw = torch.load(args.pretrained, map_location="cpu", weights_only=False)
    pre, skipped = map_fairseq_to_hf(raw["model"] if "model" in raw else raw, set(ours))
    common = set(ours) & set(pre)
    diffs = relative_diffs(ours, pre)
    res = dict(ckpt=os.path.abspath(args.ckpt), pretrained=os.path.abspath(args.pretrained), n_common=len(common),
               only_in_ckpt=sorted(set(ours) - set(pre)), only_in_pretrained=sorted(set(pre) - set(ours)),
               skipped_fairseq_keys=len(skipped), max_relative_diff=diffs,
               fine_tuned=any(v > 1e-3 for v in diffs.values()))
    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)
    for g in sorted(diffs):
        print(f"{g:20s} max relative difference {diffs[g]:.3e}")
    print(f"{len(common)} common tensors; only in checkpoint: {len(res['only_in_ckpt'])}; "
          f"only in pretrained: {len(res['only_in_pretrained'])}; fine-tuned: {res['fine_tuned']}")


if __name__ == "__main__":
    main()
