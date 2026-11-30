"""Collect results/*.json into summary.md, and compute per-channel threshold calibration.

Calibration question: a bank sets the decision threshold on clean audio. What happens to the
false rejection of genuine callers (FRR) and the false acceptance of clones (FAR) when the call
arrives through G.711, GSM or Opus, and how much does re-calibrating on that channel recover?
Each channel's scores are split 50/50 (stratified, fixed seed): thresholds are chosen on the
first half and measured on the second half.
Also writes calibration/<tag>.json files that the service reads through VG_POLICY.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from scripts.eval_itw import read_labels  # noqa: E402
from voiceguard.metrics import eer, rates_at, threshold_at_frr  # noqa: E402

CH_NAMES = {"none": "Gốc 16 kHz", "nb8k": "Băng hẹp 8 kHz", "g711u": "G.711 μ-law", "gsm": "GSM 06.10",
            "amrnb": "AMR-NB 12.2 kbit/s", "amrwb": "AMR-WB 12.65 kbit/s",
            "g722": "G.722", "opus12": "Opus 12 kbit/s", "mp3_32": "MP3 32 kbit/s"}


def load_scores(path):
    with open(path) as f:
        return {k: float(v) for k, v in (line.split() for line in f)}


def split(names, labels, seed=0):
    rng = np.random.default_rng(seed)
    a, b = [], []
    for lab in (0, 1):
        group = [n for n in names if labels[n] == lab]
        rng.shuffle(group)
        a += group[: len(group) // 2]
        b += group[len(group) // 2:]
    return a, b


def bona_spoof(scores, names, labels):
    return (np.array([scores[n] for n in names if labels[n] == 1]),
            np.array([scores[n] for n in names if labels[n] == 0]))


def calibrate(cal_scores, test_scores, names, labels):
    """Thresholds from the calibration half of cal_scores, rates on the test half of test_scores."""
    cal, test = split(sorted(names), labels)
    cb, cs = bona_spoof(cal_scores, cal, labels)
    tb, ts = bona_spoof(test_scores, test, labels)
    t_eer = eer(cb, cs)[1]
    t_frr1 = threshold_at_frr(cb, 0.01)
    frr_e, far_e = rates_at(tb, ts, t_eer)
    frr_1, far_1 = rates_at(tb, ts, t_frr1)
    return dict(t_eer=t_eer, t_frr1=t_frr1, frr_at_teer=frr_e, far_at_teer=far_e,
                frr_at_tfrr1=frr_1, far_at_tfrr1=far_1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--labels", required=True)
    ap.add_argument("--clean_tag", default="clean_4s")
    args = ap.parse_args()
    labels = read_labels(args.labels)
    R = {}
    for p in sorted(glob.glob(os.path.join(args.results, "*.json"))):
        with open(p) as f:
            d = json.load(f)
        if "eer" in d:
            R[d["tag"]] = d
    md = ["# Kết quả tổng hợp", "", "| Tag | Kênh | Độ dài | N | EER % | CI 95% | minDCF | FAR@FRR1% | file/s |",
          "|---|---|---|---|---|---|---|---|---|"]
    for tag, d in R.items():
        lo, hi = d["eer_ci95"]
        ci = f"{100 * lo:.2f}–{100 * hi:.2f}" if lo is not None else "-"
        md.append(f"| {tag} | {d['channel']} | {d['duration']} | {d['n_bonafide'] + d['n_spoof']} | "
                  f"{100 * d['eer']:.2f} | {ci} | {d['min_dcf_asv5']:.4f} | {100 * d['far_at_frr1']:.2f} | "
                  f"{d.get('files_per_second')} |")

    clean_path = os.path.join(args.results, "scores", f"{args.clean_tag}.txt")
    os.makedirs("calibration", exist_ok=True)
    if os.path.exists(clean_path):
        clean = load_scores(clean_path)
        md += ["", "## Hiệu chỉnh ngưỡng theo kênh (nửa hiệu chỉnh / nửa kiểm tra)", "",
               "| Kênh | Ngưỡng từ | FRR@t_EER % | FAR@t_EER % | FRR@t_FRR1 % | FAR@t_FRR1 % |",
               "|---|---|---|---|---|---|"]
        for tag in R:
            if not tag.endswith("_4s") or R[tag].get("fp16"):
                continue
            sc = load_scores(os.path.join(args.results, "scores", f"{tag}.txt"))
            names = [n for n in sc if n in clean and n in labels]
            ch = R[tag]["channel"]
            for src, cal_scores in (("âm thanh gốc", clean), ("chính kênh này", sc)):
                if ch == "none" and src == "chính kênh này":
                    continue
                c = calibrate(cal_scores, sc, names, labels)
                md.append(f"| {CH_NAMES.get(ch, ch)} | {src} | {100 * c['frr_at_teer']:.2f} | "
                          f"{100 * c['far_at_teer']:.2f} | {100 * c['frr_at_tfrr1']:.2f} | "
                          f"{100 * c['far_at_tfrr1']:.2f} |")
            full_b, full_s = bona_spoof(sc, names, labels)
            with open(os.path.join("calibration", f"{tag}.json"), "w") as f:
                json.dump(dict(t_medium=threshold_at_frr(full_b, 0.07), t_high=threshold_at_frr(full_b, 0.01),
                               t_eer=eer(full_b, full_s)[1],
                               source=f"In-the-Wild, kênh {ch}, cửa sổ 4 s, {len(names)} tệp; "
                                      "t_medium ở FRR 7%, t_high ở FRR 1%"), f, indent=2, ensure_ascii=False)

    for name in ("parity.json",):
        p = os.path.join(args.results, name)
        if os.path.exists(p):
            with open(p) as f:
                md += ["", "## Tương đương fairseq / transformers", "", "```",
                       json.dumps(json.load(f)["summary"], indent=2), "```"]
    for p in sorted(glob.glob(os.path.join(args.results, "bench_*.json"))):
        with open(p) as f:
            b = json.load(f)
        md += ["", f"## Chi phí tính toán: {os.path.basename(p)} ({b.get('gpu') or b.get('cpu')}, "
               f"{b['threads']} luồng)", "",
               f"Tham số: frontend {b['params']['frontend'] / 1e6:.1f} M, backend {b['params']['backend'] / 1e6:.3f} M",
               "", "| Loại | Độ chính xác | Độ dài s | Frontend | Backend | Toàn bộ | RTF |", "|---|---|---|---|---|---|---|"]
        for r in b["rows"]:
            if r["kind"] == "macs":
                md.append(f"| GMACs | - | {r['duration_s']} | {r['frontend_gmacs']:.2f} | "
                          f"{r['backend_gmacs']:.3f} | {r['frontend_gmacs'] + r['backend_gmacs']:.2f} | - |")
            elif r["kind"] == "throughput":
                md.append(f"| Lô {r['batch']} × 4 s | {r['precision']} | - | - | - | {r['ms_median']:.1f} ms; "
                          f"{r['windows_per_s']:.1f} cửa sổ/s; ~{r['calls_at_hop']:.0f} cuộc gọi | - |")
            else:
                md.append(f"| ms (trung vị) | {r['precision']} | {r['duration_s']} | {r['frontend_ms_median']:.1f} | "
                          f"{r['backend_ms_median']:.1f} | {r['e2e_ms_median']:.1f} | {r['rtf']:.3f} |")
    out = os.path.join(args.results, "summary.md")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
