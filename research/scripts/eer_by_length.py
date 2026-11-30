"""EER by original clip length for several models, from In-the-Wild score files already written (no GPU).

Same length groups as duration_breakdown.py (Chapter 2): < 2 s, 2-4 s, 4-6 s, >= 6 s. Per group and channel:
EER of each model and its paired delta against the baseline (bootstrap 1000, stratified by label, seed 2026).
A model whose loss is concentrated in short clips (repeated to 4 s) points at a silence / repetition cue;
a loss spread over every group points at a shift of the encoder.
  python scripts/eer_by_length.py --data_dir $ITW_DIR --labels $ITW_LABELS \
      --models control_L24 codecaug_L24 codecaug_L24_lrh4 codecaug_L24_head control_L24_lrh4
"""
import argparse
import json
import os
import sys

import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from scripts.eval_itw import read_labels  # noqa: E402
from scripts.paired_delta import fast_eer  # noqa: E402
from scripts.summarize import load_scores  # noqa: E402

GROUPS = [(0, 2), (2, 4), (4, 6), (6, None)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--models", nargs="+", required=True, help="score tag prefixes; the baseline is the E3 scores")
    ap.add_argument("--channels", nargs="+", default=["clean", "gsm", "opus12"])
    ap.add_argument("--scores_dir", default="results/scores")
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", default="results/eer_by_length")
    args = ap.parse_args()

    labels = read_labels(args.labels)
    names = sorted(labels)
    dur = np.array([sf.info(os.path.join(args.data_dir, n + ".wav")).duration for n in names])
    y = np.array([labels[n] for n in names])
    res = {}
    lines = []
    for ch in args.channels:
        base = load_scores(os.path.join(args.scores_dir, f"{ch}_4s.txt"))
        sb = np.array([base[n] for n in names])
        res[ch] = {}
        lines += [f"## {ch}", "", "| Mô hình | " + " | ".join(
            f"{lo}–{hi} s" if hi else f"≥ {lo} s" for lo, hi in GROUPS) + " |", "|---" * (len(GROUPS) + 1) + "|"]
        counts = []
        for lo, hi in GROUPS:
            m = (dur >= lo) & (dur < hi if hi else True)
            counts.append(f"{int((m & (y == 1)).sum())} / {int((m & (y == 0)).sum())}")
        lines.append("| N thật / giả | " + " | ".join(counts) + " |")
        lines.append("| baseline | " + " | ".join(
            f"{100 * fast_eer(sb[(dur >= lo) & (dur < hi if hi else True) & (y == 1)], sb[(dur >= lo) & (dur < hi if hi else True) & (y == 0)]):.2f}"
            for lo, hi in GROUPS) + " |")
        for model in args.models:
            sc = load_scores(os.path.join(args.scores_dir, f"{model}_{ch}_4s.txt"))
            sm = np.array([sc[n] for n in names])
            rng = np.random.default_rng(args.seed)
            cells, res[ch][model] = [], []
            for lo, hi in GROUPS:
                m = (dur >= lo) & (dur < hi if hi else True)
                ib, isp = np.flatnonzero(m & (y == 1)), np.flatnonzero(m & (y == 0))
                em, eb = fast_eer(sm[ib], sm[isp]), fast_eer(sb[ib], sb[isp])
                d = np.empty(args.n_boot)
                for k in range(args.n_boot):
                    b, s = rng.choice(ib, len(ib)), rng.choice(isp, len(isp))
                    d[k] = fast_eer(sm[b], sm[s]) - fast_eer(sb[b], sb[s])
                ci = np.percentile(d, [2.5, 97.5])
                res[ch][model].append(dict(group=[lo, hi], n_bonafide=len(ib), n_spoof=len(isp), eer_base=float(eb),
                                           eer_model=float(em), delta=float(em - eb), delta_ci95=[float(v) for v in ci]))
                cells.append(f"{100 * em:.2f} ({100 * (em - eb):+.2f}; {100 * ci[0]:+.2f}…{100 * ci[1]:+.2f})")
            lines.append(f"| {model} | " + " | ".join(cells) + " |")
            print(ch, model, " ".join(cells), flush=True)
        lines.append("")
    lines.append("Ô: EER % (Δ so với baseline; KTC 95% ghép cặp của Δ), window 4 s.")
    with open(args.out + ".json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    with open(args.out + ".md", "w", encoding="utf-8") as f:
        f.write("# EER theo độ dài gốc của đoạn (In-the-Wild)\n\n" + "\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
