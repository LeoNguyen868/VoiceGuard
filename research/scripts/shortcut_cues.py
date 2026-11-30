"""AUC of trivial cues (duration, RMS level, leading and trailing silence) for bonafide vs spoof.

If a cue alone separates the classes (AUC > 0.7), an EER on that set also measures the cue, not only the
detector. Reported overall and per spoof system (against all bonafide clips) when the source names systems.
AUC is folded to >= 0.5. Silence: samples more than 40 dB below the clip's peak.
Sources (one of):
  --systems FILE --data_dir DIR   SEA-Spoof systems.txt ('<name> <label> <category> <spoof_type> <system> ...')
  --labels FILE --data_dir DIR    'name label' lines or In-the-Wild meta.csv; no per-system breakdown
  --la_root ROOT --split SPLIT    ASVspoof 2019 LA protocol; systems are the attack ids (A01...)
  python scripts/shortcut_cues.py --data_dir ../../data/vi_seaspoof/flac --systems ../../data/vi_seaspoof/systems.txt \
      --out results/shortcut_seavi_raw.json
  python scripts/shortcut_cues.py --data_dir $ITW_DIR --labels $ITW_LABELS --out results/shortcut_itw.json
  python scripts/shortcut_cues.py --la_root $LA --split train --out results/shortcut_la_train.json
"""
import argparse
import json
import os
import sys

import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from scripts.eval_itw import read_labels  # noqa: E402
from scripts.train import PROTOCOLS  # noqa: E402
# after torch (imported by scripts.*): with sklearn first, torch's c10.dll fails to load on Windows
from sklearn.metrics import roc_auc_score  # noqa: E402

CUES = ["duration_s", "rms_db", "lead_silence_s", "trail_silence_s"]


def cues(path):
    x, sr = sf.read(path, dtype="float32")
    if x.ndim > 1:
        x = x.mean(1)
    a = np.abs(x)
    nz = np.flatnonzero(a > 10 ** (-40 / 20) * (a.max() + 1e-9))
    lead = nz[0] / sr if len(nz) else len(x) / sr
    trail = (len(x) - 1 - nz[-1]) / sr if len(nz) else 0.0
    return len(x) / sr, 20 * np.log10(np.sqrt((x ** 2).mean()) + 1e-9), lead, trail


def read_rows(args):
    """[(name, path, 'bonafide' | 'spoof', system)]."""
    if args.la_root:
        rows = []
        with open(os.path.join(args.la_root, "ASVspoof2019_LA_cm_protocols", PROTOCOLS[args.split])) as f:
            for line in f:
                p = line.split()
                rows.append((p[1], os.path.join(args.la_root, f"ASVspoof2019_LA_{args.split}", "flac", p[1] + ".flac"),
                             p[-1], p[3]))
        return rows
    files = {os.path.splitext(f)[0]: f for f in os.listdir(args.data_dir) if f.lower().endswith((".flac", ".wav"))}
    if args.systems:
        lines = [line.split() for line in open(args.systems, encoding="utf-8")]
        return [(r[0], os.path.join(args.data_dir, files[r[0]]), r[1], r[4]) for r in lines]
    labels = read_labels(args.labels)
    names = [n for n in sorted(files) if n in labels]
    if len(names) < 0.99 * len(labels):
        sys.exit(f"only {len(names)} of {len(labels)} labelled clips found in {args.data_dir}")
    return [(n, os.path.join(args.data_dir, files[n]), "bonafide" if labels[n] else "spoof", "spoof") for n in names]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir")
    ap.add_argument("--systems", help="SEA-Spoof systems.txt")
    ap.add_argument("--labels", help="'name label' lines or In-the-Wild meta.csv")
    ap.add_argument("--la_root", help="ASVspoof 2019 LA root (instead of --data_dir)")
    ap.add_argument("--split", default="train", choices=sorted(PROTOCOLS))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if bool(args.la_root) == bool(args.data_dir) or (args.data_dir and bool(args.systems) == bool(args.labels)):
        sys.exit("give --la_root, or --data_dir with exactly one of --systems and --labels")
    rows = read_rows(args)
    feat = {r[0]: cues(r[1]) for r in rows}
    bona = [r[0] for r in rows if r[2] == "bonafide"]
    is_bona = set(bona)

    def auc(names):
        y = np.array([n in is_bona for n in names])
        f = np.array([feat[n] for n in names])
        return {c: round(float(max(a, 1 - a)), 3) for c, a in zip(CUES, (roc_auc_score(y, f[:, j]) for j in range(len(CUES))))}

    def median(names):
        return {c: round(float(v), 2) for c, v in zip(CUES, np.median([feat[n] for n in names], 0))}

    out = {"all": dict(n=len(rows), auc=auc([r[0] for r in rows])), "bonafide": dict(n=len(bona), median=median(bona))}
    for s in sorted({r[3] for r in rows if r[2] == "spoof"}):
        sp = [r[0] for r in rows if r[2] == "spoof" and r[3] == s]
        out[s] = dict(n=len(sp), auc=auc(bona + sp), median=median(sp))
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    for k, v in out.items():
        print(f"{k:28s} n={v['n']:5d}", v.get("auc", ""), v.get("median", ""))


if __name__ == "__main__":
    main()
