"""Weight-space ensemble (WiSE-FT): theta = (1 - alpha) * theta_base + alpha * theta_finetuned.

Both checkpoints must have the same architecture; keys are matched strictly. Integer buffers
(BatchNorm num_batches_tracked) are taken from the fine-tuned model. With --freeze_bn the BatchNorm
statistics are identical in both models, so averaging leaves them unchanged.
  python scripts/wiseft.py --base ckpt/nes2netx_itw_vg.pt --ft ckpt/codecaug_L24.pt --alpha 0.5 \
      --out ckpt/wiseft_codecaug_L24_a05.pt
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from voiceguard.model import load_detector, save_detector  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--ft", required=True)
    ap.add_argument("--alpha", type=float, required=True, help="weight of the fine-tuned model")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    base, _ = load_detector(args.base)
    ft, info = load_detector(args.ft)
    sb, sf = base.state_dict(), ft.state_dict()
    if sb.keys() != sf.keys():
        raise KeyError("the two checkpoints do not have the same parameters")
    mixed = {k: (1 - args.alpha) * sb[k] + args.alpha * sf[k] if sb[k].is_floating_point() else sf[k] for k in sb}
    base.load_state_dict(mixed, strict=True)
    save_detector(base, args.out, wiseft=dict(base=os.path.abspath(args.base), ft=os.path.abspath(args.ft),
                                              alpha=args.alpha, ft_trained=info.get("trained")))
    diff = max(float((mixed[k] - sb[k]).abs().max()) for k in sb if sb[k].is_floating_point())
    print(f"saved {args.out} (alpha {args.alpha}); max |theta - theta_base| = {diff:.3e}")


if __name__ == "__main__":
    main()
