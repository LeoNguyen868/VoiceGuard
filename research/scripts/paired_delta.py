"""EER difference between a model and the baseline per channel, with a paired bootstrap 95% CI.

Both models are scored on the same In-the-Wild clips (window 4 s), so each bootstrap replicate resamples
one set of clips (stratified by label) and recomputes both EERs on it. The CI of the difference is then
much tighter than the overlap of two independent CIs.
  python scripts/paired_delta.py --labels $ITW_LABELS --model codecaug_L24
writes results/delta_<model>.json and .md, or delta_<model>_vs_<base>.* with --base (delta in points;
negative = the model is better).
In-the-Wild has about 58 speakers with hundreds of clips each, and clips of one speaker are not
independent, so the clip-level CI can be too narrow. --meta (ITW meta.csv) adds a speaker-level CI:
each replicate resamples whole speakers. It runs after the clip-level bootstrap with its own seed, so
the clip-level numbers do not change.
"""
import argparse
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from scripts.criteria import CHANNELS  # noqa: E402
from scripts.eval_itw import read_labels  # noqa: E402
from scripts.summarize import load_scores  # noqa: E402

HELD_OUT = {"amrnb", "amrwb", "g722"}  # codecs in neither training nor model selection


def fast_eer(bona, spoof):
    """EER at the crossing of FRR and FAR over all thresholds; matches voiceguard.metrics.eer."""
    s = np.concatenate([bona, spoof])
    y = np.concatenate([np.ones(len(bona)), np.zeros(len(spoof))])[np.argsort(s, kind="mergesort")]
    frr = np.cumsum(y) / len(bona)
    far = 1 - np.cumsum(1 - y) / len(spoof)
    i = np.argmin(np.abs(frr - far))
    return (frr[i] + far[i]) / 2


def read_speakers(meta):
    """{clip name: speaker} from ITW meta.csv (file,speaker,label)."""
    with open(meta, encoding="utf-8", newline="") as f:
        return {os.path.splitext(r["file"])[0]: r["speaker"] for r in csv.DictReader(f)}


def speaker_ci(am, ab, y, spk, n_boot, seed):
    """95% CI of EER(am) - EER(ab) when whole speakers are resampled with replacement."""
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(spk == s) for s in np.unique(spk)]
    d = np.full(n_boot, np.nan)
    for k in range(n_boot):
        idx = np.concatenate([groups[j] for j in rng.integers(len(groups), size=len(groups))])
        b, s = idx[y[idx] == 1], idx[y[idx] == 0]
        if len(b) and len(s):
            d[k] = fast_eer(am[b], am[s]) - fast_eer(ab[b], ab[s])
    return [float(v) for v in np.nanpercentile(d, [2.5, 97.5])], len(groups)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--model", required=True, help="score tag prefix, e.g. codecaug_L24 -> codecaug_L24_gsm_4s")
    ap.add_argument("--base", default="", help="baseline prefix ('' = the E3 scores, e.g. gsm_4s)")
    ap.add_argument("--scores_dir", default="results/scores")
    ap.add_argument("--meta", default="", help="ITW meta.csv: also report a speaker-level CI")
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out_dir", default="results")
    args = ap.parse_args()

    labels = read_labels(args.labels)
    speakers = read_speakers(args.meta) if args.meta else None
    rng = np.random.default_rng(args.seed)
    tag = lambda prefix, ch: f"{prefix}_{ch}_4s" if prefix else f"{ch}_4s"  # noqa: E731
    rows = {}
    for ch, name in CHANNELS:
        pm, pb = (os.path.join(args.scores_dir, tag(p, ch) + ".txt") for p in (args.model, args.base))
        if not (os.path.exists(pm) and os.path.exists(pb)):
            continue
        sm, sb = load_scores(pm), load_scores(pb)
        names = sorted(set(sm) & set(sb) & set(labels))
        y = np.array([labels[n] for n in names])
        am, ab = np.array([sm[n] for n in names]), np.array([sb[n] for n in names])
        ib, isp = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
        em, eb = fast_eer(am[ib], am[isp]), fast_eer(ab[ib], ab[isp])
        d = np.empty(args.n_boot)
        for k in range(args.n_boot):
            b, s = rng.choice(ib, len(ib)), rng.choice(isp, len(isp))
            d[k] = fast_eer(am[b], am[s]) - fast_eer(ab[b], ab[s])
        lo, hi = np.percentile(d, [2.5, 97.5])
        rows[ch] = dict(name=name, n=len(names), eer_model=em, eer_base=eb, delta=em - eb,
                        delta_ci95=[float(lo), float(hi)], held_out=ch in HELD_OUT)
        print(f"{ch:7s} base {100 * eb:6.2f}  model {100 * em:6.2f}  delta {100 * (em - eb):+6.2f} "
              f"(CI {100 * lo:+.2f}; {100 * hi:+.2f})", flush=True)
        if speakers:
            spk = np.array([speakers.get(n, "?") for n in names])
            ci, n_spk = speaker_ci(am, ab, y, spk, args.n_boot, args.seed + 1)
            rows[ch].update(delta_ci95_speaker=ci, n_speakers=n_spk)
            print(f"        speaker-level CI {100 * ci[0]:+.2f}; {100 * ci[1]:+.2f} ({n_spk} speakers)", flush=True)

    out = dict(model=args.model, base=args.base or "baseline", n_boot=args.n_boot, seed=args.seed, channels=rows)
    base = os.path.join(args.out_dir, f"delta_{args.model}" + (f"_vs_{args.base}" if args.base else ""))
    with open(base + ".json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    pct = lambda x: f"{100 * x:.2f}"  # noqa: E731
    head = "| Kênh | N | EER baseline % | EER mô hình % | ΔEER (điểm) | KTC 95% của Δ |"
    lines = [f"# ΔEER {args.model} so với {args.base or 'baseline'} (window 4 s, bootstrap ghép cặp {args.n_boot} lần)", "",
             head + (" KTC 95% theo người nói |" if speakers else ""), "|---" * (7 if speakers else 6) + "|"]
    for ch, r in rows.items():
        mark = " *" if r["held_out"] else ""
        line = (f"| {r['name']}{mark} | {r['n']} | {pct(r['eer_base'])} | {pct(r['eer_model'])} | "
                f"{100 * r['delta']:+.2f} | {100 * r['delta_ci95'][0]:+.2f}; {100 * r['delta_ci95'][1]:+.2f} |")
        if "delta_ci95_speaker" in r:
            line += f" {100 * r['delta_ci95_speaker'][0]:+.2f}; {100 * r['delta_ci95_speaker'][1]:+.2f} |"
        lines.append(line)
    lines += ["", "* Codec không có trong huấn luyện lẫn chọn mô hình."]
    with open(base + ".md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
