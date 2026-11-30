"""Check that the transformers port gives the same outputs as the original fairseq model.

Runs on the machine where the original pipeline works (fairseq + xlsr2_300m.pt). Loads the
original model exactly like Nes2Net/eval.py but with strict key checking, loads the converted
VoiceGuard checkpoint, and compares logits file by file.

  python scripts/verify_parity.py --nes2net_dir ../Nes2Net --xlsr ../Nes2Net/xlsr2_300m.pt \
      --orig_ckpt ../Nes2Net/WavLM_Nes2Net_X_ITW.pt --vg_ckpt ckpt/nes2netx_itw_vg.pt \
      --data_dir ../Nes2Net/data/in_the_wild --n 200 \
      [--golden ../Nes2Net/scores/<the 5.42% run>.txt]
"""
import argparse
import json
import os
import sys
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from voiceguard.audio import load_audio  # noqa: E402
from voiceguard.model import load_detector  # noqa: E402


def load_original(nes2net_dir, xlsr, ckpt, device):
    sys.path.insert(0, os.path.abspath(nes2net_dir))
    cwd = os.getcwd()
    os.chdir(os.path.dirname(os.path.abspath(xlsr)))  # SSLModel opens 'xlsr2_300m.pt' from cwd
    try:
        from model_scripts.wav2vec2_Nes2Net_X import wav2vec2_Nes2Net_no_Res_w_allT as Model
        args = SimpleNamespace(n_output_logits=2, Nes_ratio=[8, 8], SE_ratio=[1], dilation=1,
                               pool_func='mean', agg='SEA')
        model = Model(args, device).to(device)
    finally:
        os.chdir(cwd)
    sd = torch.load(ckpt, map_location=device)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"original checkpoint mismatch: {len(missing)} missing, "
                           f"{len(unexpected)} unexpected, e.g. {missing[:3]} {unexpected[:3]}")
    return model.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nes2net_dir", required=True)
    ap.add_argument("--xlsr", required=True)
    ap.add_argument("--orig_ckpt", required=True)
    ap.add_argument("--vg_ckpt", required=True)
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--golden", help="score file of an earlier run of the original eval.py")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="results/parity.json")
    args = ap.parse_args()

    orig = load_original(args.nes2net_dir, args.xlsr, args.orig_ckpt, args.device)
    port, _ = load_detector(args.vg_ckpt, args.device)
    files = sorted(f for f in os.listdir(args.data_dir) if f.endswith((".wav", ".flac")))[:args.n]
    golden = {}
    if args.golden:
        with open(args.golden) as f:
            golden = {k: float(v) for k, v in (line.split() for line in f)}

    rows = []
    with torch.no_grad():
        for f in files:
            x = torch.from_numpy(load_audio(os.path.join(args.data_dir, f))).unsqueeze(0).to(args.device)
            a = orig(x)[0].cpu().numpy()
            assert not orig.ssl_model.model.training, "original SSL model switched to train mode"
            a2 = orig(x)[0].cpu().numpy()
            b = port(x)[0].cpu().numpy()
            stem = os.path.splitext(f)[0]
            rows.append(dict(file=stem, orig=a.tolist(), port=b.tolist(),
                             repeat_diff=float(np.abs(a - a2).max()),
                             max_abs_diff=float(np.abs(a - b).max()),
                             golden=golden.get(stem)))
    d = np.array([r["max_abs_diff"] for r in rows])
    s_orig = np.array([r["orig"][1] for r in rows])
    s_port = np.array([r["port"][1] for r in rows])
    summary = dict(n=len(rows), max_abs_logit_diff=float(d.max()), mean_abs_logit_diff=float(d.mean()),
                   score_corr=float(np.corrcoef(s_orig, s_port)[0, 1]),
                   orig_deterministic=bool(max(r["repeat_diff"] for r in rows) == 0.0))
    g = [(r["golden"], r["orig"][1]) for r in rows if r["golden"] is not None]
    if g:
        g = np.array(g)
        summary["golden_n"] = len(g)
        summary["golden_max_abs_diff_vs_orig"] = float(np.abs(g[:, 0] - g[:, 1]).max())
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(dict(summary=summary, rows=rows), fh, indent=1)
    print(json.dumps(summary, indent=2))
    # Every later experiment uses the port, so a mismatch must stop run_gpu_all.sh (set -e).
    failed = []
    if summary["max_abs_logit_diff"] > 1e-2:
        failed.append("port differs from the original model by more than 1e-2")
    if not summary["orig_deterministic"]:
        failed.append("the original model is not deterministic (train mode?)")
    if summary.get("golden_max_abs_diff_vs_orig", 0) > 1e-3:
        failed.append("the original model no longer reproduces the golden score file")
    if failed:
        print("PARITY FAILED: " + "; ".join(failed))
        sys.exit(1)
    print("PARITY OK")


if __name__ == "__main__":
    main()
