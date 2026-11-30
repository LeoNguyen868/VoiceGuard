"""EER by clip length, from score files already written by eval_itw.py (no model needed).

61% of In-the-Wild clips are shorter than 4 s, so a fixed d-second protocol repeats them to d
seconds, while longer clips are cut. Splitting the paired scores by clip length separates the two
effects: within one length group the clips are the same, only the audio the model sees differs.

  python scripts/duration_breakdown.py --data_dir $ITW_DIR --labels $ITW_LABELS
"""
import argparse
import json
import os
import sys

import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from scripts.eval_itw import read_labels  # noqa: E402
from scripts.summarize import load_scores  # noqa: E402
from voiceguard.metrics import bootstrap_eer_ci, eer  # noqa: E402

TAGS = ["clean_1s", "clean_2s", "clean_3s", "clean_4s", "clean_6s", "clean_full",
        "nb8k_4s", "g711u_4s", "gsm_4s", "amrnb_4s", "amrwb_4s", "opus12_4s"]
GROUPS = [(0, 2), (2, 4), (4, 6), (6, None)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--results", default="results")
    args = ap.parse_args()

    labels = read_labels(args.labels)
    names = sorted(labels)
    dur = np.array([sf.info(os.path.join(args.data_dir, n + ".wav")).duration for n in names])
    y = np.array([labels[n] for n in names]) == 1
    res = dict(n=len(names), length_s={}, groups=[], duration_only_eer=eer(-dur[y], -dur[~y])[0])
    for lab, m in (("bonafide", y), ("spoof", ~y)):
        res["length_s"][lab] = dict(n=int(m.sum()), mean=float(dur[m].mean()), median=float(np.median(dur[m])),
                                    below_4s=float(np.mean(dur[m] < 4)))

    scores = {}
    for t in TAGS:
        s = load_scores(os.path.join(args.results, "scores", t + ".txt"))
        scores[t] = np.array([s[n] for n in names])
    print("length      n_bona  n_spoof  " + "  ".join(f"{t:>10}" for t in TAGS))
    for lo, hi in GROUPS:
        m = (dur >= lo) & (dur < (hi or np.inf))
        g = dict(lo=lo, hi=hi, n_bonafide=int((m & y).sum()), n_spoof=int((m & ~y).sum()), eer={}, eer_ci95={})
        for t in TAGS:
            b, s = scores[t][m & y], scores[t][m & ~y]
            g["eer"][t] = eer(b, s)[0]
            g["eer_ci95"][t] = bootstrap_eer_ci(b, s)
        res["groups"].append(g)
        print(f"{lo}-{hi or 'inf':<3} s  {g['n_bonafide']:>7}  {g['n_spoof']:>7}  "
              + "  ".join(f"{100 * g['eer'][t]:>10.2f}" for t in TAGS))
    print(f"EER of clip length alone as a score (shorter = bona fide): {100 * res['duration_only_eer']:.2f}%")
    with open(os.path.join(args.results, "duration_breakdown.json"), "w") as f:
        json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
