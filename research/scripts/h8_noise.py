"""H8: does the model score real speech as fake once its background noise is removed?

process: writes a copy of the clip set to <out_dir>/<mode>/ for eval_itw.py. Bona fide clips of
--source are changed, every other clip is copied unchanged, and <out_dir>/<mode>_labels.txt lists them.
  pass   STFT and inverse STFT with unit gain (control for the processing itself)
  gate   spectral gating: per frequency, the mean and std (dB) of the quietest 10% of frames; bins
         below mean + 2 std are attenuated by --reduce_db (noise suppression)
  noise  white noise added at --noise_db (frame RMS, dBFS), e.g. a VIVOS-like floor on Common Voice
compare: paired change of the bona fide scores of --source against the original scores and against
the pass control, FRR at the In-the-Wild thresholds, EER against the (unchanged) spoofs, and the
median noise floor before and after.

  python scripts/h8_noise.py process --systems S --groups G --data_dir RAW --source vivos --mode gate --out_dir h8
  python scripts/h8_noise.py compare --groups G --source vivos --data_dir RAW --out_dir h8 --orig seavi_raw_base_clean_4s \
      --tags h8_vivos_pass h8_vivos_gate --pass_tag h8_vivos_pass --calibration calibration/clean_4s.json --out results/h8_vivos
"""
import argparse
import json
import os
import shutil
import sys

import numpy as np
import soundfile as sf
from scipy.signal import istft, stft

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from scripts.bona_acoustics import features  # noqa: E402
from scripts.summarize import load_scores  # noqa: E402
from voiceguard.metrics import eer  # noqa: E402

NPERSEG = 512


def gate(wav, sr, reduce_db):
    _, _, s = stft(wav, sr, nperseg=NPERSEG)
    mag_db = 20 * np.log10(np.abs(s) + 1e-10)
    energy = (np.abs(s) ** 2).sum(0)
    quiet = energy <= np.percentile(energy, 10)
    mu, sd = mag_db[:, quiet].mean(1, keepdims=True), mag_db[:, quiet].std(1, keepdims=True)
    gain = np.where(mag_db > mu + 2 * sd, 1.0, 10 ** (-reduce_db / 20))
    _, y = istft(s * gain, sr, nperseg=NPERSEG)
    return y[: len(wav)]


def passthrough(wav, sr):
    _, _, s = stft(wav, sr, nperseg=NPERSEG)
    _, y = istft(s, sr, nperseg=NPERSEG)
    return y[: len(wav)]


def add_noise(wav, noise_db, rng):
    return wav + 10 ** (noise_db / 20) * rng.standard_normal(len(wav))


def process(args):
    rows = [line.split() for line in open(args.systems, encoding="utf-8") if line.strip()]
    source = dict(line.split()[:2] for line in open(args.groups, encoding="utf-8") if line.strip())
    out = os.path.join(args.out_dir, args.mode)
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    changed = 0
    with open(os.path.join(args.out_dir, f"{args.mode}_labels.txt"), "w", encoding="utf-8") as lab:
        for r in rows:
            name, src, dst = r[0], os.path.join(args.data_dir, r[0] + ".flac"), os.path.join(out, r[0] + ".flac")
            lab.write(f"{name} {r[1]}\n")
            if r[1] == "bonafide" and source.get(name) == args.source:
                wav, sr = sf.read(src, dtype="float32")
                wav = wav.mean(1) if wav.ndim > 1 else wav
                y = {"pass": lambda: passthrough(wav, sr), "gate": lambda: gate(wav, sr, args.reduce_db),
                     "noise": lambda: add_noise(wav, args.noise_db, rng)}[args.mode]()
                sf.write(dst, np.clip(y, -1, 1).astype(np.float32), sr)
                changed += 1
            else:
                shutil.copyfile(src, dst)
    print(f"{args.mode}: {changed} bona fide clips of '{args.source}' changed, {len(rows) - changed} copied -> {out}")


def compare(args):
    source = dict(line.split()[:2] for line in open(args.groups, encoding="utf-8") if line.strip())
    bona = sorted(n for n, s in source.items() if s == args.source)
    cal = json.load(open(args.calibration))
    orig = load_scores(os.path.join(args.scores_dir, args.orig + ".txt"))
    ref = load_scores(os.path.join(args.scores_dir, args.pass_tag + ".txt"))
    res = dict(source=args.source, n=len(bona), calibration=cal, conditions={})
    floors = {"original": np.median([features(os.path.join(args.data_dir, n + ".flac"))["noise_floor_db"] for n in bona])}
    lines = [f"# H8, giọng thật nguồn {args.source} (N = {len(bona)})", "",
             "| Điều kiện | Nhiễu nền (dB) | Trung vị score | Δ so với gốc | Δ so với pass | FRR t_eer / t_tb / t_cao % | EER với giả % |",
             "|---|---|---|---|---|---|---|"]
    for tag in [args.orig] + args.tags:
        sc = orig if tag == args.orig else load_scores(os.path.join(args.scores_dir, tag + ".txt"))
        mode = tag.rsplit("_", 1)[-1]
        if tag != args.orig and mode not in floors:
            floors[mode] = np.median([features(os.path.join(args.out_dir, mode, n + ".flac"))["noise_floor_db"] for n in bona])
        b = np.array([sc[n] for n in bona])
        spoof = np.array([v for k, v in sc.items() if k not in source])
        r = dict(noise_floor_db=float(floors["original" if tag == args.orig else mode]), median_score=float(np.median(b)),
                 median_delta_vs_orig=float(np.median(b - np.array([orig[n] for n in bona]))),
                 median_delta_vs_pass=float(np.median(b - np.array([ref[n] for n in bona]))),
                 frr={t: float(np.mean(b < cal[t])) for t in ("t_eer", "t_medium", "t_high") if t in cal},
                 eer_vs_spoof=float(eer(b, spoof)[0]))
        res["conditions"][tag] = r
        lines.append(f"| {tag} | {r['noise_floor_db']:.1f} | {r['median_score']:.2f} | {r['median_delta_vs_orig']:+.2f} | "
                     f"{r['median_delta_vs_pass']:+.2f} | " + " / ".join(f"{100 * v:.1f}" for v in r["frr"].values())
                     + f" | {100 * r['eer_vs_spoof']:.1f} |")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out + ".json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    with open(args.out + ".md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["process", "compare"])
    ap.add_argument("--systems", help="'name label ...' rows (process)")
    ap.add_argument("--groups", required=True, help="'name source' rows for bona fide clips")
    ap.add_argument("--data_dir", required=True, help="original <name>.flac files")
    ap.add_argument("--source", required=True, help="bona fide source to change, e.g. vivos")
    ap.add_argument("--mode", choices=["pass", "gate", "noise"])
    ap.add_argument("--reduce_db", type=float, default=30.0)
    ap.add_argument("--noise_db", type=float, default=-58.0)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--orig", help="score tag of the original clips (compare)")
    ap.add_argument("--tags", nargs="*", default=[], help="score tags of processed sets, named ..._<mode> (compare)")
    ap.add_argument("--pass_tag", help="score tag of the pass control (compare)")
    ap.add_argument("--scores_dir", default="results/scores")
    ap.add_argument("--calibration", help="In-the-Wild thresholds of the model (compare)")
    ap.add_argument("--out", help="output prefix (compare)")
    args = ap.parse_args()
    process(args) if args.cmd == "process" else compare(args)


if __name__ == "__main__":
    main()
