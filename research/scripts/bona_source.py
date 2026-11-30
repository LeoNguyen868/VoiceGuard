"""Score of bona fide clips by source (e.g. Common Voice vs VIVOS in SEA-Spoof Vietnamese).

For each score file: per bona fide source, the median score and the FRR at the model's In-the-Wild
thresholds (calibration/<model>_<channel>_4s.json: t_eer, t_medium at FRR 7%, t_high at FRR 1%); the
FAR of all spoofs at t_eer; and the EER of every bona fide source against every spoof system and
against all spoofs. Higher score = bona fide. Uses existing score files only.

  python scripts/bona_source.py --groups results/seavi_bona_groups.tsv --systems ../../data/vi_seaspoof/systems.txt \
      --tags seavi_norm_base_clean_4s seavi_norm_codecaug_L24_head_clean_4s --out results/seavi_bona_source
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from scripts.summarize import load_scores  # noqa: E402
from voiceguard.metrics import eer  # noqa: E402


# criteria.py writes only t_medium and t_high for fine-tuned models; t_eer is in the baseline files
THRESHOLDS = ("t_eer", "t_medium", "t_high")


def calibration_of(tag, calib_dir):
    """seavi_<version>_<model>_<channel>_4s -> calibration/<model>_<channel>_4s.json (base: <channel>_4s)."""
    key = tag.split("_", 2)[2]
    key = key[len("base_"):] if key.startswith("base_") else key
    path = os.path.join(calib_dir, key + ".json")
    return json.load(open(path)) if os.path.exists(path) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", required=True, help="'name source' rows for bona fide clips")
    ap.add_argument("--systems", required=True, help="'name label ... system' rows, as eer_by_system.py")
    ap.add_argument("--tags", nargs="+", required=True)
    ap.add_argument("--scores_dir", default="results/scores")
    ap.add_argument("--calibration", default="calibration")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    source = dict(line.split()[:2] for line in open(args.groups, encoding="utf-8") if line.strip())
    rows = [line.split() for line in open(args.systems, encoding="utf-8") if line.strip()]
    system = {r[0]: r[4] for r in rows if r[1] == "spoof"}
    sources, systems = sorted(set(source.values())), sorted(set(system.values()))
    out, lines = {}, []
    for tag in args.tags:
        sc = load_scores(os.path.join(args.scores_dir, tag + ".txt"))
        cal = calibration_of(tag, args.calibration)
        spoof_all = np.array([sc[n] for n in system if n in sc])
        res = dict(calibration=cal, sources={})
        for src in sources:
            b = np.array([sc[n] for n, s in source.items() if s == src and n in sc])
            r = dict(n=len(b), median=float(np.median(b)), eer_all_spoof=float(eer(b, spoof_all)[0]),
                     eer_by_system={k: float(eer(b, np.array([sc[n] for n, s in system.items() if s == k and n in sc]))[0])
                                    for k in systems})
            if cal:
                r["frr"] = {t: float(np.mean(b < cal[t])) for t in THRESHOLDS if t in cal}
            res["sources"][src] = r
        res["spoof_median"] = float(np.median(spoof_all))
        if cal and "t_eer" in cal:
            res["far_all_spoof_at_t_eer"] = float(np.mean(spoof_all >= cal["t_eer"]))
        out[tag] = res
        lines += [f"## {tag}", "", f"Trung vị score giả: {res['spoof_median']:.2f}"
                  + (f"; FAR tại t_eer của ITW: {100 * res['far_all_spoof_at_t_eer']:.1f}%" if "far_all_spoof_at_t_eer" in res else ""), "",
                  "| Nguồn thật | N | Trung vị | FRR t_eer / t_tb / t_cao % | EER với mọi giả % | " + " | ".join(systems) + " |",
                  "|---" * (5 + len(systems)) + "|"]
        for src, r in res["sources"].items():
            frr = " / ".join(f"{100 * r['frr'][t]:.1f}" if t in r.get("frr", {}) else "-" for t in THRESHOLDS) if cal else "-"
            lines.append(f"| {src} | {r['n']} | {r['median']:.2f} | {frr} | {100 * r['eer_all_spoof']:.1f} | "
                         + " | ".join(f"{100 * r['eer_by_system'][k]:.1f}" for k in systems) + " |")
        lines.append("")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out + ".json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    with open(args.out + ".md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
