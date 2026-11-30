"""Probe with Vietnamese labels: does the encoder already carry what separates Vietnamese spoofs?

Linear probes, one per hidden state (layer_stats.py features of SEA-Spoof Vietnamese), are trained
with Vietnamese labels and tested on spoof systems never seen in training (--test_systems). Bona fide
clips are split by --groups (speaker, or corpus when speakers are unknown), so no group has clips on
both sides; clips without a group stay on the training side. The layer is chosen on held-out systems
inside the training side (--val_systems, with their own bona fide groups), never on the test side.
Reported on the same test clips: every layer (descriptive), the chosen layer per test system, the
original model (--scores, bona fide logit), and two floors fitted on the same split: log clip duration
alone (the duration shortcut), and an acoustic floor (duration, noise floor as the 10th percentile of
20 ms frame RMS in dB, log share of energy above 4 kHz). Bona fide clips are microphone recordings and
every spoof is clean synthesis, so a probe could separate "recorded" from "synthetic" without any
synthesis artefact; it has to beat the acoustic floor to show more than that.

  python scripts/probe_vi.py --feats feats/seavi_norm_none --systems ../../data/vi_seaspoof/systems.txt \
      --data_dir ../../data/vi_seaspoof/flac --groups results/seavi_bona_groups.tsv \
      --train_systems A B C D --val_systems C D --test_systems E F \
      --scores results/scores/seavi_norm_base_clean_4s.txt --out results/probe_vi_norm_none
"""
import argparse
import json
import os
import sys

import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from scripts.layer_probe import load, probe_layer  # noqa: E402
from scripts.summarize import load_scores  # noqa: E402
from voiceguard.metrics import eer  # noqa: E402


def take_groups(groups, clips_of, share, rng):
    """Whole groups, in random order, until they hold at least `share` of the clips."""
    order = sorted(groups)
    rng.shuffle(order)
    total, picked, n = sum(len(clips_of[g]) for g in order), [], 0
    for g in order:
        if n >= share * total:
            break
        picked.append(g)
        n += len(clips_of[g])
    return picked


def split_bona(bona, group, test_groups, test_share, val_share, rng):
    """-> (fit, val, test) bona fide clip lists and a note on how validation was split."""
    clips_of = {}
    for n in bona:
        if n in group:
            clips_of.setdefault(group[n], []).append(n)
    test_g = set(test_groups) if test_groups else set(take_groups(clips_of, clips_of, test_share, rng))
    test = [n for g in sorted(test_g) for n in clips_of[g]]
    train_g = {g: c for g, c in clips_of.items() if g not in test_g}
    ungrouped = [n for n in bona if n not in group]
    if len(train_g) >= 5:
        val_g = set(take_groups(train_g, train_g, val_share, rng))
        val = [n for g in sorted(val_g) for n in train_g[g]]
        fit = [n for g in sorted(train_g) if g not in val_g for n in train_g[g]] + ungrouped
        note = f"validation by group ({len(val_g)} of {len(train_g)} groups)"
    else:
        rest = sorted([n for c in train_g.values() for n in c] + ungrouped)
        rng.shuffle(rest)
        k = int(round(val_share * len(rest)))
        val, fit = rest[:k], rest[k:]
        note = f"validation by clip (only {len(train_g)} groups on the training side)"
    return fit, val, test, note


def acoustic(path):
    """[log duration, noise floor dB, log share of energy above 4 kHz] of one clip."""
    wav, sr = sf.read(path, dtype="float32")
    wav = wav.mean(1) if wav.ndim > 1 else wav
    hop = int(0.02 * sr)
    frames = wav[: len(wav) // hop * hop].reshape(-1, hop) if len(wav) >= hop else wav[None]
    rms_db = 20 * np.log10(np.maximum(np.sqrt((frames ** 2).mean(1)), 1e-5))
    power = np.abs(np.fft.rfft(wav)) ** 2
    freq = np.fft.rfftfreq(len(wav), 1 / sr)
    high = power[freq > 4000].sum() / max(power.sum(), 1e-12)
    return [np.log(max(len(wav) / sr, 1e-3)), float(np.percentile(rms_db, 10)), float(np.log10(high + 1e-10))]


def eer_of(score, names, label):
    s = np.array([score[n] for n in names])
    y = np.array([label[n] for n in names])
    return float(eer(s[y == 1], s[y == 0])[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feats", required=True, help="layer_stats.py prefix (<prefix>.npy, <prefix>.json)")
    ap.add_argument("--systems", required=True, help="'name label ... system' rows, as eer_by_system.py")
    ap.add_argument("--data_dir", required=True, help="<name>.flac files, for the duration floor")
    ap.add_argument("--groups", required=True, help="'name group' rows for bona fide clips (speaker or corpus)")
    ap.add_argument("--train_systems", nargs="+", required=True)
    ap.add_argument("--val_systems", nargs="+", required=True, help="subset of --train_systems held out to pick the layer")
    ap.add_argument("--test_systems", nargs="+", required=True)
    ap.add_argument("--test_groups", nargs="*", help="bona fide groups for the test side (default: random, --test_share)")
    ap.add_argument("--test_share", type=float, default=0.5)
    ap.add_argument("--val_share", type=float, default=0.2)
    ap.add_argument("--scores", help="original model's score file on the same clips")
    ap.add_argument("--C", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    if not set(args.val_systems) <= set(args.train_systems) or set(args.train_systems) & set(args.test_systems):
        sys.exit("--val_systems must be inside --train_systems, and --test_systems disjoint from them")
    rows = [line.split() for line in open(args.systems, encoding="utf-8") if line.strip()]
    label = {r[0]: int(r[1] == "bonafide") for r in rows}
    system = {r[0]: r[4] for r in rows if r[1] == "spoof"}
    missing = (set(args.train_systems) | set(args.test_systems)) - set(system.values())
    if missing:
        sys.exit(f"unknown systems: {sorted(missing)}; known: {sorted(set(system.values()))}")
    group = dict(line.split()[:2] for line in open(args.groups, encoding="utf-8") if line.strip())

    x, meta = load(args.feats)
    pos = {n: i for i, n in enumerate(meta["names"])}
    absent = [n for n in label if n not in pos]
    if len(absent) > 0.01 * len(label):
        sys.exit(f"{len(absent)} of {len(label)} clips have no features in {args.feats}")
    bona = sorted(n for n in label if label[n] == 1 and n in pos)
    rng = np.random.default_rng(args.seed)
    fit_b, val_b, test_b, note = split_bona(bona, group, args.test_groups, args.test_share, args.val_share, rng)
    assert not {group.get(n) for n in test_b} & {group.get(n) for n in fit_b + val_b}, "a group on both sides"

    def spoof_of(systems):
        return sorted(n for n, s in system.items() if s in systems and n in pos)

    fit_s = spoof_of(set(args.train_systems) - set(args.val_systems))
    val_s, train_s, test_s = spoof_of(set(args.val_systems)), spoof_of(set(args.train_systems)), spoof_of(set(args.test_systems))
    sets = dict(fit=fit_b + fit_s, val=val_b + val_s, train=fit_b + val_b + train_s, test=test_b + test_s)
    counts = {k: dict(bonafide=sum(label[n] for n in v), spoof=sum(1 - label[n] for n in v)) for k, v in sets.items()}
    print(f"bona fide split: {len(fit_b)} fit / {len(val_b)} val / {len(test_b)} test clips, {note}; "
          f"{len(set(group.get(n) for n in test_b))} groups on the test side; counts {counts}")
    if counts["test"]["bonafide"] < 100 or counts["val"]["bonafide"] < 50:
        sys.exit("too few bona fide clips on the validation or test side")

    def feats(names, layer):
        return np.asarray(x[[pos[n] for n in names], layer], dtype=np.float32)

    def y_of(names):
        return np.array([label[n] for n in names])

    per_layer = {}
    for layer in range(meta["n_states"]):
        val_score = probe_layer(feats(sets["fit"], layer), y_of(sets["fit"]), args.C, args.seed)(feats(sets["val"], layer))
        test_score = probe_layer(feats(sets["train"], layer), y_of(sets["train"]), args.C, args.seed)(feats(sets["test"], layer))
        per_layer[layer] = dict(val=eer_of(dict(zip(sets["val"], val_score)), sets["val"], label),
                                test=eer_of(dict(zip(sets["test"], test_score)), sets["test"], label),
                                scores=dict(zip(sets["test"], test_score.tolist())))
        print(f"layer {layer:2d}: val {100 * per_layer[layer]['val']:5.2f}  test {100 * per_layer[layer]['test']:5.2f}", flush=True)
    chosen = min(per_layer, key=lambda k: per_layer[k]["val"])
    chosen_scores = per_layer[chosen]["scores"]

    ac = {n: acoustic(os.path.join(args.data_dir, n + ".flac")) for n in sets["train"] + sets["test"]}

    def floor_of(cols):
        fitted = probe_layer(np.array([[ac[n][c] for c in cols] for n in sets["train"]]), y_of(sets["train"]), args.C, args.seed)
        return dict(zip(sets["test"], fitted(np.array([[ac[n][c] for c in cols] for n in sets["test"]])).tolist()))

    floor, acoustic_floor = floor_of([0]), floor_of([0, 1, 2])
    base = load_scores(args.scores) if args.scores else None

    def by_system(score):
        out = {"all": eer_of(score, sets["test"], label)}
        for s in args.test_systems:
            names = test_b + [n for n in test_s if system[n] == s]
            out[s] = eer_of(score, names, label)
        return out

    res = dict(feats=os.path.abspath(args.feats), C=args.C, seed=args.seed, split_note=note, counts=counts,
               train_systems=args.train_systems, val_systems=args.val_systems, test_systems=args.test_systems,
               test_groups=sorted({group[n] for n in test_b}), chosen_layer=chosen,
               layers={str(k): dict(val=v["val"], test=v["test"]) for k, v in per_layer.items()},
               chosen=by_system(chosen_scores), duration_floor=by_system(floor),
               acoustic_floor=by_system(acoustic_floor), original_model=by_system(base) if base else None)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out + ".json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    cols = ["chosen", "duration_floor", "acoustic_floor"] + (["original_model"] if base else [])
    lines = [f"# Probe tiếng Việt: lớp {chosen} (chọn trên {', '.join(args.val_systems)}), EER % trên tập test", "",
             "| Nhóm | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for k in ["all"] + args.test_systems:
        lines.append(f"| {k} | " + " | ".join(f"{100 * res[c][k]:.2f}" for c in cols) + " |")
    lines += ["", "| Lớp | val | test |", "|---|---|---|"]
    lines += [f"| {k} | {100 * v['val']:.2f} | {100 * v['test']:.2f} |" for k, v in res["layers"].items()]
    lines += ["", f"Chia bona fide: {note}. Số đoạn: {counts}."]
    with open(args.out + ".md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines[:len(args.test_systems) + 5]))


if __name__ == "__main__":
    main()
