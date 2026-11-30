"""Pick device-diverse bona fide clips from a Common Voice release and convert them for train.py.

Reads <cv_dir>/<tsv> (Common Voice columns client_id and path; clips in <cv_dir>/clips), keeps at most
--per_speaker clips per client_id, draws --n clips with a fixed seed so that as many speakers as
possible appear, converts each to 16 kHz mono FLAC with ffmpeg and writes the list of FLAC paths for
train.py --extra_bona, plus <list>.json with the counts.

  python scripts/prep_bona_list.py --cv_dir data/cv-corpus-en --n 2580 --out_dir data/cv_en_flac --list data/cv_en_bona.txt
"""
import argparse
import csv
import json
import os
import subprocess
import sys

import numpy as np


def pick(rows, n, per_speaker, seed):
    """Round-robin over shuffled speakers: one clip from each speaker, then a second, ... up to per_speaker."""
    rng = np.random.default_rng(seed)
    by_spk = {}
    for r in rows:
        by_spk.setdefault(r["client_id"], []).append(r["path"])
    speakers = sorted(by_spk)
    rng.shuffle(speakers)
    for s in speakers:
        rng.shuffle(by_spk[s])
    out = []
    for k in range(per_speaker):
        for s in speakers:
            if len(out) == n:
                return out
            if k < len(by_spk[s]):
                out.append((s, by_spk[s][k]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cv_dir", required=True)
    ap.add_argument("--tsv", default="validated.tsv")
    ap.add_argument("--n", type=int, default=2580)
    ap.add_argument("--per_speaker", type=int, default=3)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--list", required=True)
    args = ap.parse_args()
    with open(os.path.join(args.cv_dir, args.tsv), encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE))
    chosen = pick(rows, args.n, args.per_speaker, args.seed)
    if len(chosen) < args.n:
        sys.exit(f"only {len(chosen)} clips available with --per_speaker {args.per_speaker}")
    os.makedirs(args.out_dir, exist_ok=True)
    paths = []
    for _, clip in chosen:
        dst = os.path.join(args.out_dir, os.path.splitext(clip)[0] + ".flac")
        if not os.path.exists(dst):
            subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", os.path.join(args.cv_dir, "clips", clip),
                            "-ac", "1", "-ar", "16000", dst], check=True)
        paths.append(os.path.abspath(dst))
    with open(args.list, "w", encoding="utf-8") as f:
        f.writelines(p + "\n" for p in paths)
    info = dict(cv_dir=os.path.abspath(args.cv_dir), tsv=args.tsv, n=len(paths), speakers=len({s for s, _ in chosen}),
                per_speaker=args.per_speaker, seed=args.seed)
    with open(os.path.splitext(args.list)[0] + ".json", "w") as f:
        json.dump(info, f, indent=2)
    print(info)


if __name__ == "__main__":
    main()
