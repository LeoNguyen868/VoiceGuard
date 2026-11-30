"""Convert the authors' wav2vec2_Nes2Net_X checkpoint (fairseq naming) to VoiceGuard format.

Does not need fairseq. Fails if any tensor is left unmapped or any model weight is missing.
  python scripts/convert_checkpoint.py --src /path/WavLM_Nes2Net_X_ITW.pt --dst ckpt/nes2netx_itw_vg.pt
"""
import argparse
import os
import sys
from datetime import datetime, timezone

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from voiceguard.model import (FORMAT, ITW_BACKEND_CFG, Nes2NetXDetector,  # noqa: E402
                              convert_original_state_dict, sha256_file)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--fp16", action="store_true", help="store weights in FP16 (half the size)")
    args = ap.parse_args()

    sd = torch.load(args.src, map_location="cpu", weights_only=False)
    if isinstance(sd, dict) and "state_dict" in sd and not any(k.startswith("ssl_model") for k in sd):
        sd = sd["state_dict"]
    model = Nes2NetXDetector()
    new_sd, skipped = convert_original_state_dict(sd, model)
    model.load_state_dict(new_sd, strict=True)  # raises on any missing/unexpected key
    print(f"source tensors: {len(sd)}, converted: {len(new_sd)}, "
          f"skipped (unused by features_only): {len(skipped)} {sorted(set(k.split('.')[0] for k in skipped))}")
    if args.fp16:
        new_sd = {k: (v.half() if v.is_floating_point() else v) for k, v in new_sd.items()}
    os.makedirs(os.path.dirname(os.path.abspath(args.dst)), exist_ok=True)
    torch.save(dict(format=FORMAT, backend_cfg=ITW_BACKEND_CFG, state_dict=new_sd,
                    source=os.path.basename(args.src), source_sha256=sha256_file(args.src),
                    converted_at=datetime.now(timezone.utc).isoformat()), args.dst)
    print(f"saved {args.dst} ({os.path.getsize(args.dst) / 2**20:.0f} MiB)")


if __name__ == "__main__":
    main()
