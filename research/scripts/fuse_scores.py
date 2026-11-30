"""Training-free combinations of existing score files: score fusion across models, and test-time
augmentation (TTA) across channels of the same model.

Each combination is a list of score tags. Every tag is first standardised without labels (median and
interquartile range over all clips of that file), then the standardised scores are averaged clip by
clip. The EER of each combination on the given labels is reported with a paired bootstrap CI of its
difference from --ref (1000 resamples, stratified by label, seed 2026).

  python scripts/fuse_scores.py --labels LABELS --ref clean_4s \
      --combo fuse_D2_D5=codecaug_L24_head_clean_4s,control_L24_head_clean_4s \
      --combo tta_base=clean_4s,g711u_4s,amrnb_4s,opus12_4s --out results/fuse_itw_clean
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from scripts.eval_itw import read_labels  # noqa: E402
from scripts.paired_delta import fast_eer  # noqa: E402
from scripts.summarize import load_scores  # noqa: E402


def standardise(sc):
    v = np.array(list(sc.values()))
    med, iqr = np.median(v), np.subtract(*np.percentile(v, [75, 25]))
    return {k: (x - med) / max(iqr, 1e-9) for k, x in sc.items()}


def combine(tags, scores_dir):
    parts = [standardise(load_scores(os.path.join(scores_dir, t + ".txt"))) for t in tags]
    names = set(parts[0]).intersection(*parts[1:])
    return {n: float(np.mean([p[n] for p in parts])) for n in names}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--ref", required=True, help="score tag the combinations are compared with")
    ap.add_argument("--combo", action="append", required=True, help="name=tag1,tag2,...")
    ap.add_argument("--scores_dir", default="results/scores")
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    labels = read_labels(args.labels)
    ref = load_scores(os.path.join(args.scores_dir, args.ref + ".txt"))
    combos = {c.split("=", 1)[0]: c.split("=", 1)[1].split(",") for c in args.combo}
    res = {}
    for name, tags in combos.items():
        sc = combine(tags, args.scores_dir)
        names = sorted(n for n in sc if n in labels and n in ref)
        y = np.array([labels[n] for n in names])
        a, b = np.array([sc[n] for n in names]), np.array([ref[n] for n in names])
        e_a, e_b = fast_eer(a[y == 1], a[y == 0]), fast_eer(b[y == 1], b[y == 0])
        rng = np.random.default_rng(args.seed)
        ib, isp = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
        deltas = []
        for _ in range(args.n_boot):
            i, j = rng.choice(ib, len(ib)), rng.choice(isp, len(isp))
            deltas.append(fast_eer(a[i], a[j]) - fast_eer(b[i], b[j]))
        lo, hi = np.percentile(deltas, [2.5, 97.5])
        res[name] = dict(tags=tags, n=len(names), eer=float(e_a), eer_ref=float(e_b), delta=float(e_a - e_b),
                         delta_ci95=[float(lo), float(hi)])
    with open(args.out + ".json", "w") as f:
        json.dump(dict(ref=args.ref, labels=os.path.abspath(args.labels), combos=res), f, indent=2)
    lines = [f"| Tổ hợp | N | EER % | EER {args.ref} % | Δ (KTC 95%) |", "|---|---|---|---|---|"]
    lines += [f"| {k} | {r['n']} | {100 * r['eer']:.2f} | {100 * r['eer_ref']:.2f} | {100 * r['delta']:+.2f} "
              f"({100 * r['delta_ci95'][0]:+.2f}; {100 * r['delta_ci95'][1]:+.2f}) |" for k, r in res.items()]
    with open(args.out + ".md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
