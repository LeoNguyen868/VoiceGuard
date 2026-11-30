"""EER per spoof system and per duration bucket, for one or more score files on the same set.

Per system: all bonafide clips vs that system's clips. Per duration bucket: bonafide and spoof clips whose
length (in --data_dir) falls in the bucket, so a model cannot win on length alone inside a bucket.
95% CI by bootstrap (1000 resamples, stratified by label).
  python scripts/eer_by_system.py --systems ../../data/vi_seaspoof/systems.txt --data_dir ../../data/vi_seaspoof/flac \
      --tags seavi_raw_base_clean_4s seavi_raw_codecaug_L24_head_clean_4s --out results/seavi_raw_clean_by_system
"""
import argparse
import json
import os
import sys

import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from scripts.paired_delta import fast_eer  # noqa: E402
from scripts.summarize import load_scores  # noqa: E402

BUCKETS = [(0, 2), (2, 3), (3, 4), (4, float("inf"))]


def eer_ci(bona, spoof, n_boot, rng):
    vals = [fast_eer(rng.choice(bona, len(bona)), rng.choice(spoof, len(spoof))) for _ in range(n_boot)]
    return fast_eer(bona, spoof), *np.percentile(vals, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--systems", required=True)
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--tags", nargs="+", required=True)
    ap.add_argument("--scores_dir", default="results/scores")
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", required=True, help="path without extension; writes .json and .md")
    args = ap.parse_args()
    rows = [line.split() for line in open(args.systems, encoding="utf-8")]
    dur = {r[0]: sf.info(os.path.join(args.data_dir, r[0] + ".flac")).duration for r in rows}
    groups = {"Tất cả": [r[0] for r in rows]}
    bona = [r[0] for r in rows if r[1] == "bonafide"]
    for s in sorted({r[4] for r in rows if r[1] == "spoof"}):
        groups[s] = bona + [r[0] for r in rows if r[4] == s]
    for lo, hi in BUCKETS:
        groups[f"độ dài {lo}–{hi if hi < 99 else '∞'} s"] = [n for n in dur if lo <= dur[n] < hi]
    is_bona = set(bona)
    out = {}
    for tag in args.tags:
        sc = load_scores(os.path.join(args.scores_dir, tag + ".txt"))
        rng = np.random.default_rng(args.seed)
        out[tag] = {}
        for g, names in groups.items():
            b = np.array([sc[n] for n in names if n in is_bona])
            s = np.array([sc[n] for n in names if n not in is_bona])
            if len(b) < 10 or len(s) < 10:
                continue
            e, lo, hi = eer_ci(b, s, args.n_boot, rng)
            out[tag][g] = dict(n_bonafide=len(b), n_spoof=len(s), eer=float(e), eer_ci95=[float(lo), float(hi)])
    with open(args.out + ".json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    lines = ["| Nhóm | N thật | N giả | " + " | ".join(f"EER % {t}" for t in args.tags) + " |",
             "|---|---|---|" + "---|" * len(args.tags)]
    for g in groups:
        first = next((out[t][g] for t in args.tags if g in out[t]), None)
        if first is None:
            continue
        cells = [f"{100 * out[t][g]['eer']:.2f} ({100 * out[t][g]['eer_ci95'][0]:.2f}–{100 * out[t][g]['eer_ci95'][1]:.2f})"
                 for t in args.tags]
        lines.append(f"| {g} | {first['n_bonafide']} | {first['n_spoof']} | " + " | ".join(cells) + " |")
    with open(args.out + ".md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
