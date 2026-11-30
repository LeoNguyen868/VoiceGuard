"""AdaBN: re-estimate the classifier's BatchNorm statistics on unlabeled clips of the target domain.

Nothing is trained and the encoder is untouched. The clips of one eval_itw.py cache (one dataset, one
channel, 4 s windows) are split into the fixed stratified halves of summarize.split. The first half
adapts: every BatchNorm layer of the Nes2Net-X classifier gets its running mean and variance reset and
re-estimated as the plain average over that half (--adapt bona: its bona fide clips only, as an
enterprise would use its normal call traffic; --adapt mixed: all its clips, labels unused). The second
half is scored with the adapted model and compared with --ref (score file of the original model on the
same clips): EER of both and a paired bootstrap CI of the difference (1000 resamples, seed 2026).
--layers final adapts only the classifier's last BatchNorm (1024 channels, right before mean pooling
and the linear output layer); all adapts all of them. --blend a keeps part of the source statistics:
mean and variance become (1 - a) * source + a * target, as the prior-weighted estimate of Schneider et
al. (NeurIPS 2020); a = 1 replaces them.

  python scripts/adabn.py --ckpt ckpt/nes2netx_itw_vg.pt --cache CACHE/in_the_wild_none_4s.npy \
      --labels in_the_wild_labels.txt --adapt bona --ref results/scores/clean_4s.txt --tag adabn_bona_itw_clean
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from scripts.eval_itw import read_labels  # noqa: E402
from scripts.paired_delta import fast_eer  # noqa: E402
from scripts.summarize import load_scores, split  # noqa: E402
from voiceguard.model import load_detector  # noqa: E402


def batches(arr, rows, size):
    for i in range(0, len(rows), size):
        yield torch.from_numpy(np.array(arr[rows[i:i + size]], dtype=np.float32))


@torch.no_grad()
def adapt_bn(model, arr, rows, batch_size, device, amp, layers="all", blend=1.0):
    """Reset the chosen BatchNorm layers of the classifier, re-estimate their statistics on arr[rows],
    then mix them with the source statistics by `blend`."""
    if layers == "final":
        bns = [model.backend.bn]
    else:
        bns = [m for m in model.backend.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    source = [(m.running_mean.clone(), m.running_var.clone()) for m in bns]
    for m in bns:
        m.reset_running_stats()
        m.momentum = None  # cumulative average over all batches
        m.train()
    for x in batches(arr, rows, batch_size):
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            model(x.to(device))
    model.eval()
    for m, (mu, var) in zip(bns, source):
        m.running_mean.copy_((1 - blend) * mu + blend * m.running_mean)
        m.running_var.copy_((1 - blend) * var + blend * m.running_var)
    return len(bns)


@torch.no_grad()
def score(model, arr, rows, batch_size, device, amp):
    out = []
    for x in batches(arr, rows, batch_size):
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            out.append(model(x.to(device))[:, 1].float().cpu().numpy())
    return np.concatenate(out)


def paired(a, b, y, n_boot, seed):
    rng = np.random.default_rng(seed)
    ib, isp = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    d = []
    for _ in range(n_boot):
        i, j = rng.choice(ib, len(ib)), rng.choice(isp, len(isp))
        d.append(fast_eer(a[i], a[j]) - fast_eer(b[i], b[j]))
    return [float(x) for x in np.percentile(d, [2.5, 97.5])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--cache", required=True, help="eval_itw.py cache .npy (clip names in the .json next to it)")
    ap.add_argument("--labels", required=True)
    ap.add_argument("--adapt", choices=["bona", "mixed"], default="bona")
    ap.add_argument("--layers", choices=["all", "final"], default="all")
    ap.add_argument("--blend", type=float, default=1.0, help="weight of the target statistics (1 = replace)")
    ap.add_argument("--ref", required=True, help="score file of the original model on the same clips")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out_dir", default="results")
    args = ap.parse_args()

    labels = read_labels(args.labels)
    arr = np.load(args.cache, mmap_mode="r")
    with open(os.path.splitext(args.cache)[0] + ".json") as f:
        names = json.load(f)
    pos = {n: i for i, n in enumerate(names)}
    adapt_half, eval_half = split(sorted(n for n in names if n in labels), labels)
    adapt_rows = [pos[n] for n in adapt_half if args.adapt == "mixed" or labels[n] == 1]
    eval_rows = [pos[n] for n in eval_half]
    amp = args.fp16 and args.device.startswith("cuda")

    model, info = load_detector(args.ckpt, args.device)
    n_bn = adapt_bn(model, arr, adapt_rows, args.batch_size, args.device, amp, args.layers, args.blend)
    assert not model.training
    s = score(model, arr, eval_rows, args.batch_size, args.device, amp)
    os.makedirs(os.path.join(args.out_dir, "scores"), exist_ok=True)
    with open(os.path.join(args.out_dir, "scores", args.tag + ".txt"), "w") as f:
        f.writelines(f"{n} {v}\n" for n, v in zip(eval_half, s))

    ref = load_scores(args.ref)
    y = np.array([labels[n] for n in eval_half])
    b = np.array([ref[n] for n in eval_half])
    e_a, e_b = fast_eer(s[y == 1], s[y == 0]), fast_eer(b[y == 1], b[y == 0])
    res = dict(tag=args.tag, cache=os.path.abspath(args.cache), adapt=args.adapt, layers=args.layers, blend=args.blend,
               n_bn_layers=n_bn,
               n_adapt=len(adapt_rows), n_eval=len(eval_rows), eer=float(e_a), eer_ref=float(e_b),
               delta=float(e_a - e_b), delta_ci95=paired(s, b, y, args.n_boot, args.seed), model=info)
    with open(os.path.join(args.out_dir, args.tag + ".json"), "w") as f:
        json.dump(res, f, indent=2, default=str)
    print(f"{args.tag}: {n_bn} BN layers adapted on {len(adapt_rows)} clips ({args.adapt}); eval half {len(eval_rows)} "
          f"clips: EER {100 * e_a:.2f}% vs original {100 * e_b:.2f}%, delta {100 * (e_a - e_b):+.2f} "
          f"({100 * res['delta_ci95'][0]:+.2f}; {100 * res['delta_ci95'][1]:+.2f})")


if __name__ == "__main__":
    main()
