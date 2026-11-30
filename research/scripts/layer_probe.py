"""Layer-wise probes: which encoder layer separates bona fide from spoof, under which channel.

One logistic regression per hidden state is trained on --train features from layer_stats.py (for
example ASVspoof 2019 LA, standardised with the training statistics), and every --test set is scored
with it. Each test set is split into the same two stratified halves as criteria.py: the first half
(dev) is where choices such as which layers to keep are made, the second half (test) is only
reported, so In-the-Wild is never used to select and to report the same number.

  python scripts/layer_probe.py --train feats/la_train_none --test feats/itw_none feats/itw_gsm feats/seavi_norm_none \
      --labels $ITW_LABELS $SEAVI_LABELS --out results/probe_la_none
writes <out>.json and <out>.md (EER % per hidden state and test set: dev half, test half, whole set).
Several --labels files are merged; every test set must have labels for nearly all its clips.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from scripts.eval_itw import read_labels  # noqa: E402
from scripts.summarize import split  # noqa: E402
from voiceguard.metrics import eer  # noqa: E402
# after torch (imported by scripts.*): with sklearn first, torch's c10.dll fails to load on Windows
from sklearn.linear_model import LogisticRegression  # noqa: E402


def load(prefix):
    with open(prefix + ".json") as f:
        meta = json.load(f)
    return np.load(prefix + ".npy", mmap_mode="r"), meta


def probe_layer(x_train, y_train, c, seed):
    """Standardise with the training statistics, then fit a class-balanced logistic regression."""
    mu, sd = x_train.mean(0), x_train.std(0) + 1e-6
    clf = LogisticRegression(C=c, class_weight="balanced", max_iter=2000, random_state=seed)
    clf.fit((x_train - mu) / sd, y_train)
    return lambda x: clf.decision_function((x - mu) / sd)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True, help="layer_stats.py prefix with labels (e.g. LA train)")
    ap.add_argument("--test", nargs="+", required=True, help="layer_stats.py prefixes to score")
    ap.add_argument("--labels", nargs="*", default=[],
                    help="labels files for test sets without labels in their .json (In-the-Wild, SEA-Spoof), merged")
    ap.add_argument("--layers", type=int, nargs="*", help="hidden states to probe, default all")
    ap.add_argument("--C", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    xtr, mtr = load(args.train)
    ytr = np.array(mtr["labels"])
    ext = {}
    for path in args.labels:
        ext.update(read_labels(path))
    tests = {}
    for prefix in args.test:
        x, m = load(prefix)
        lab = dict(zip(m["names"], m["labels"])) if m.get("labels") is not None else ext
        keep = [i for i, n in enumerate(m["names"]) if n in lab]
        names = [m["names"][i] for i in keep]
        if len(keep) < 0.99 * len(m["names"]) or len({lab[n] for n in names}) < 2:
            sys.exit(f"{prefix}: labels for only {len(keep)} of {len(m['names'])} clips, or a single class")
        dev, test = split(sorted(names), lab)
        pos = {n: j for j, n in enumerate(names)}
        tests[os.path.basename(prefix)] = (x, keep, names, lab, [pos[n] for n in dev], [pos[n] for n in test])

    layers = args.layers if args.layers else list(range(mtr["n_states"]))
    rows = {}
    for layer in layers:
        score = probe_layer(np.asarray(xtr[:, layer], dtype=np.float32), ytr, args.C, args.seed)
        rows[layer] = {}
        for tag, (x, keep, names, lab, dev, test) in tests.items():
            s = score(np.asarray(x[keep, layer], dtype=np.float32))
            y = np.array([lab[n] for n in names])
            half = {}
            for part, idx in (("dev", dev), ("test", test), ("all", slice(None))):
                si, yi = s[idx], y[idx]
                half[part] = float(eer(si[yi == 1], si[yi == 0])[0])
            rows[layer][tag] = half
        print(f"layer {layer:2d}: " + "  ".join(f"{t} {100 * r['dev']:5.2f}" for t, r in rows[layer].items()), flush=True)

    out = dict(train=os.path.abspath(args.train), C=args.C, seed=args.seed, n_train=len(ytr),
               tests={t: dict(n=len(v[2]), n_dev=len(v[4]), n_test=len(v[5])) for t, v in tests.items()},
               eer={str(k): v for k, v in rows.items()})
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out + ".json", "w") as f:
        json.dump(out, f, indent=2)
    tags = list(tests)
    lines = [f"# Probe theo lớp (train: {os.path.basename(args.train)}), EER % trên nửa dev / nửa test / toàn bộ", "",
             "| Lớp | " + " | ".join(tags) + " |", "|---" * (len(tags) + 1) + "|"]
    for layer, r in rows.items():
        lines.append(f"| {layer} | " + " | ".join(" / ".join(f"{100 * r[t][p]:.2f}" for p in ("dev", "test", "all"))
                                                for t in tags) + " |")
    lines += ["", "Lớp 0 là đầu vào của lớp Transformer đầu tiên (sau CNN và positional convolution)."]
    with open(args.out + ".md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
