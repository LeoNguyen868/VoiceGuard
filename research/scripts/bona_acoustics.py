"""Does the score of bona fide clips follow their recording conditions?

For every clip of --groups (bona fide, with its source) and every spoof clip of --systems: log duration,
noise floor (10th percentile of 20 ms frame RMS, dB), dynamic range (90th minus 10th percentile, dB),
95% spectral roll-off (Hz) and log share of energy above 4 kHz. Reports the median of each feature per
bona fide source and for spoofs, and, for each score file, the Spearman correlation between score and
each feature inside each bona fide source, plus the median score by noise-floor tertile. Uses existing
audio and score files only.

  python scripts/bona_acoustics.py --groups results/seavi_bona_groups.tsv --systems ../../data/vi_seaspoof/systems.txt \
      --data_dir ../../data/vi_seaspoof/norm_flac --tags seavi_norm_base_clean_4s --out results/seavi_norm_bona_acoustics
"""
import argparse
import json
import os
import sys

import numpy as np
import soundfile as sf
from scipy.stats import spearmanr

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from scripts.summarize import load_scores  # noqa: E402

FEATURES = ("log_duration", "noise_floor_db", "dynamic_range_db", "rolloff95_hz", "log_high_share")


def features(path):
    wav, sr = sf.read(path, dtype="float32")
    wav = wav.mean(1) if wav.ndim > 1 else wav
    hop = int(0.02 * sr)
    frames = wav[: len(wav) // hop * hop].reshape(-1, hop) if len(wav) >= hop else wav[None]
    rms_db = 20 * np.log10(np.maximum(np.sqrt((frames ** 2).mean(1)), 1e-5))
    p10, p90 = np.percentile(rms_db, [10, 90])
    power = np.abs(np.fft.rfft(wav)) ** 2
    freq = np.fft.rfftfreq(len(wav), 1 / sr)
    cum = np.cumsum(power) / max(power.sum(), 1e-12)
    rolloff = float(freq[min(np.searchsorted(cum, 0.95), len(freq) - 1)])
    high = power[freq > 4000].sum() / max(power.sum(), 1e-12)
    return dict(log_duration=float(np.log(max(len(wav) / sr, 1e-3))), noise_floor_db=float(p10),
                dynamic_range_db=float(p90 - p10), rolloff95_hz=rolloff, log_high_share=float(np.log10(high + 1e-10)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", required=True, help="'name source' rows for bona fide clips")
    ap.add_argument("--systems", required=True, help="'name label ... system' rows, as eer_by_system.py")
    ap.add_argument("--data_dir", required=True, help="<name>.flac files of the version that was scored")
    ap.add_argument("--tags", nargs="+", required=True)
    ap.add_argument("--scores_dir", default="results/scores")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    source = dict(line.split()[:2] for line in open(args.groups, encoding="utf-8") if line.strip())
    rows = [line.split() for line in open(args.systems, encoding="utf-8") if line.strip()]
    group = dict(source)
    group.update({r[0]: "spoof" for r in rows if r[1] == "spoof"})
    feats = {n: features(os.path.join(args.data_dir, n + ".flac")) for n in group}
    groups = sorted(set(group.values()))
    medians = {g: {f: float(np.median([feats[n][f] for n in group if group[n] == g])) for f in FEATURES} for g in groups}
    res = dict(medians=medians, n={g: sum(1 for n in group if group[n] == g) for g in groups}, scores={})
    lines = ["| Nhóm | N | " + " | ".join(FEATURES) + " |", "|---" * (len(FEATURES) + 2) + "|"]
    lines += [f"| {g} | {res['n'][g]} | " + " | ".join(f"{medians[g][f]:.2f}" for f in FEATURES) + " |" for g in groups]
    for tag in args.tags:
        sc = load_scores(os.path.join(args.scores_dir, tag + ".txt"))
        res["scores"][tag] = {}
        lines += ["", f"## {tag}: Spearman giữa score và đặc trưng, trong từng nhóm; trung vị score theo tam phân vị nhiễu nền",
                  "", "| Nhóm | " + " | ".join(FEATURES) + " | score: nhiễu thấp / giữa / cao |", "|---" * (len(FEATURES) + 2) + "|"]
        for g in groups:
            names = [n for n in group if group[n] == g and n in sc]
            s = np.array([sc[n] for n in names])
            rho = {f: float(spearmanr(s, [feats[n][f] for n in names])[0]) for f in FEATURES}
            nf = np.array([feats[n]["noise_floor_db"] for n in names])
            cut = np.percentile(nf, [100 / 3, 200 / 3])
            terc = [float(np.median(s[m])) for m in (nf <= cut[0], (nf > cut[0]) & (nf <= cut[1]), nf > cut[1])]
            res["scores"][tag][g] = dict(spearman=rho, median_score_by_noise_tertile=terc)
            lines.append(f"| {g} | " + " | ".join(f"{rho[f]:+.2f}" for f in FEATURES) + " | "
                         + " / ".join(f"{t:.2f}" for t in terc) + " |")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out + ".json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    with open(args.out + ".md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
