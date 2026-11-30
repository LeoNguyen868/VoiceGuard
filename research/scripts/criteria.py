"""Deployment readiness: PASS/FAIL of a model against criteria fixed before the experiments.

Accuracy criteria are computed per channel from score files (window 4 s), with the same split
as summarize.py: thresholds on one stratified half, rates on the other half.
  A1  t_high (FRR 1% on the calibration half) keeps FRR <= 1.5% on the test half.
  A2  t_medium (FRR 7% on the calibration half, the FIDO FRR bound) gives FAR on the test half
      <= 15% (level 1) or <= 7% (level 2). FIDO Biometrics Requirements v4.1 use these IAPAR limits
      (BioLevel 1 and 2, modality agnostic, with FRR <= 7%); here they are an analogy, since
      In-the-Wild has no per-attack-species labels.
  A3  clean EER not above the upper end of the baseline 95% CI (no regression on clean audio).
The "uncalibrated" columns reuse the clean-audio thresholds on every channel. A2 is defined at
FRR 7%, so there a level is only given when FRR at the clean t_medium stays within 7% plus two
standard errors of the test half; otherwise the threshold breaks the FRR bound and A2 is FAIL.
Service criteria come from load_test.py: p95 window latency <= 1 s with no window later than the
2 s hop, at >= --capacity_target concurrent calls. The first decision is then due 4 s + p95 into
the call (criterion L1: <= 5 s).

The primary population is all In-the-Wild clips (short clips tiled, conservative); --min_len_s 4
gives the secondary population of clips that fill the window.

  python scripts/criteria.py --labels $ITW_LABELS --model baseline --prefix "" \
      --loadtest results/loadtest_gpu_fp16_graph_batch.json
  python scripts/criteria.py --labels $ITW_LABELS --model codecaug_L24 --prefix codecaug_L24_ ...
"""
import argparse
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from scripts.eval_itw import read_labels  # noqa: E402
from scripts.summarize import bona_spoof, load_scores, split  # noqa: E402
from voiceguard.metrics import eer, rates_at, threshold_at_frr  # noqa: E402

CHANNELS = [("clean", "Gốc 16 kHz"), ("nb8k", "Băng hẹp 8 kHz"), ("g711u", "G.711 μ-law"),
            ("gsm", "GSM 06.10"), ("amrnb", "AMR-NB 12.2 kbit/s"), ("amrwb", "AMR-WB 12.65 kbit/s"),
            ("g722", "G.722"), ("opus12", "Opus 12 kbit/s"), ("mp3_32", "MP3 32 kbit/s")]
FRR_HIGH, FRR_MEDIUM = 0.01, 0.07
A1_MAX, L1_FAR, L2_FAR = 0.015, 0.15, 0.07


def level(far):
    return "L2" if far <= L2_FAR else ("L1" if far <= L1_FAR else "FAIL")


def channel_row(scores, clean_scores, names, labels):
    cal, test = split(sorted(names), labels)
    cb, cs = bona_spoof(scores, cal, labels)
    tb, ts = bona_spoof(scores, test, labels)
    t_high, t_med = threshold_at_frr(cb, FRR_HIGH), threshold_at_frr(cb, FRR_MEDIUM)
    frr_h, far_h = rates_at(tb, ts, t_high)
    frr_m, far_m = rates_at(tb, ts, t_med)
    # Same thresholds taken from clean audio instead: what happens without per-channel calibration.
    kb = bona_spoof(clean_scores, cal, labels)[0]
    frr_h0, _ = rates_at(tb, ts, threshold_at_frr(kb, FRR_HIGH))
    frr_m0, far_m0 = rates_at(tb, ts, threshold_at_frr(kb, FRR_MEDIUM))
    # A low FAR at a threshold that rejects 20-35% of genuine callers is not a level: check the FRR bound,
    # allowing for sampling error of the test half (about 0.5 points with 10,000 bona fide clips).
    frr_bound = FRR_MEDIUM + 2 * math.sqrt(FRR_MEDIUM * (1 - FRR_MEDIUM) / len(tb))
    fb, fs = bona_spoof(scores, names, labels)
    return dict(eer=eer(fb, fs)[0], frr_high=frr_h, far_high=far_h, frr_medium=frr_m, far_medium=far_m,
                a1=frr_h <= A1_MAX, a2=level(far_m),
                uncalibrated=dict(frr_high=frr_h0, frr_medium=frr_m0, far_medium=far_m0, frr_bound=frr_bound,
                                  a1=frr_h0 <= A1_MAX, a2=level(far_m0) if frr_m0 <= frr_bound else "FAIL"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--model", required=True, help="name shown in the report, e.g. baseline")
    ap.add_argument("--prefix", default="", help="score tag prefix: tag = prefix + channel + '_4s'")
    ap.add_argument("--scores_dir", default="results/scores")
    ap.add_argument("--baseline_json", default="results/clean_4s.json", help="for the A3 CI")
    ap.add_argument("--min_len_s", type=float, default=0.0, help="secondary population: clips >= this long")
    ap.add_argument("--data_dir", help="needed with --min_len_s to read clip lengths")
    ap.add_argument("--loadtest", nargs="*", default=[])
    ap.add_argument("--capacity_target", type=int, default=100)
    ap.add_argument("--out_dir", default="results")
    ap.add_argument("--calib_dir", default="calibration", help="where the service threshold files are written")
    args = ap.parse_args()

    labels = read_labels(args.labels)
    tag = lambda ch: f"{args.prefix}{ch}_4s"  # noqa: E731
    clean = load_scores(os.path.join(args.scores_dir, tag("clean") + ".txt"))
    names = sorted(set(clean) & set(labels))
    if args.min_len_s:
        import soundfile as sf
        exts = {os.path.splitext(f)[0]: f for f in os.listdir(args.data_dir)}
        names = [n for n in names if n in exts and sf.info(os.path.join(args.data_dir, exts[n])).duration >= args.min_len_s]

    rows = {}
    for ch, _ in CHANNELS:
        path = os.path.join(args.scores_dir, tag(ch) + ".txt")
        if not os.path.exists(path):
            continue
        sc = load_scores(path)
        common = [n for n in names if n in sc]
        rows[ch] = channel_row(sc, clean, common, labels)
        rows[ch]["n"] = len(common)
    if not args.min_len_s:
        # Service thresholds of this model on each channel, on all clips (same rule as the criteria).
        os.makedirs(args.calib_dir, exist_ok=True)
        for ch, _ in CHANNELS:
            path = os.path.join(args.scores_dir, tag(ch) + ".txt")
            if ch in rows and os.path.exists(path):
                sc = load_scores(path)
                fb = bona_spoof(sc, [n for n in names if n in sc], labels)[0]
                with open(os.path.join(args.calib_dir, f"{tag(ch)}.json"), "w", encoding="utf-8") as f:
                    json.dump(dict(t_high=threshold_at_frr(fb, FRR_HIGH), t_medium=threshold_at_frr(fb, FRR_MEDIUM),
                                   source=f"{args.model}, In-the-Wild, kênh {ch}, window 4 s, {rows[ch]['n']} tệp; "
                                          "t_medium ở FRR 7%, t_high ở FRR 1%"), f, indent=2, ensure_ascii=False)
    hi = None
    if os.path.exists(args.baseline_json) and not args.min_len_s:  # CI of all clips: not comparable to a subset
        with open(args.baseline_json) as f:
            hi = json.load(f)["eer_ci95"][1]
    a3 = dict(clean_eer=rows["clean"]["eer"], baseline_ci_high=hi,
              passed=None if hi is None else rows["clean"]["eer"] <= hi)  # None = not applicable

    service = []
    for p in args.loadtest:
        with open(p) as f:
            lt = json.load(f)
        ok = [r for r in lt["levels"] if r["meets_target"]]
        best = max(ok, key=lambda r: r["calls"]) if ok else None
        service.append(dict(tag=lt["tag"], max_calls=lt["max_calls_meeting_target"],
                            p95_ms_at_max=best["p95_ms"] if best else None,
                            first_decision_s=round(4 + best["p95_ms"] / 1000, 2) if best else None,
                            l1=bool(best) and 4 + best["p95_ms"] / 1000 <= 5.0,
                            capacity=lt["max_calls_meeting_target"] >= args.capacity_target))

    pop = f"clips >= {args.min_len_s:g} s" if args.min_len_s else "all clips"
    out = dict(model=args.model, population=pop, criteria=dict(
        frr_high=FRR_HIGH, frr_medium=FRR_MEDIUM, a1_max_frr=A1_MAX, l1_far=L1_FAR, l2_far=L2_FAR,
        capacity_target=args.capacity_target), channels=rows, a3=a3, service=service)
    suffix = f"_min{args.min_len_s:g}s" if args.min_len_s else ""
    base = os.path.join(args.out_dir, f"criteria_{args.model}{suffix}")
    with open(base + ".json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    pct = lambda x: f"{100 * x:.2f}"  # noqa: E731
    lines = [f"# Tiêu chí triển khai: {args.model} ({pop}, window 4 s)", "",
             "| Kênh | N | EER % | FRR@t_cao % | A1 | FRR@t_tb % | FAR@t_tb % | A2 | A2 khi dùng ngưỡng gốc |",
             "|---|---|---|---|---|---|---|---|---|"]
    for ch, name in CHANNELS:
        if ch in rows:
            r = rows[ch]
            u = r["uncalibrated"]
            lines.append(f"| {name} | {r['n']} | {pct(r['eer'])} | {pct(r['frr_high'])} | "
                         f"{'ĐẠT' if r['a1'] else 'KHÔNG'} | {pct(r['frr_medium'])} | {pct(r['far_medium'])} | "
                         f"{r['a2']} | {u['a2']} (FRR@t_tb {pct(u['frr_medium'])}, FRR@t_cao {pct(u['frr_high'])}) |")
    lines += ["", f"A3: EER gốc {pct(a3['clean_eer'])}%, cận trên KTC baseline "
                  f"{pct(hi) if hi is not None else '-'}% -> {a3['passed']}"]
    for s in service:
        lines.append(f"Service {s['tag']}: {s['max_calls']} cuộc gọi đạt p95 <= 1 s; quyết định đầu tiên "
                     f"{s['first_decision_s']} s (L1 {s['l1']}); đạt mục tiêu {args.capacity_target}: {s['capacity']}")
    with open(base + ".md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
