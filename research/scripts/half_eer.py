"""EER on the fixed In-the-Wild dev half (the split of summarize.py and layer_probe.py).

Choices made during development (e.g. the go/no-go check of distill.py) read only the dev half;
the test half and the other datasets stay untouched until the final run, so the test half is
computed only with --test. --dev_labels_out writes the dev half of the first tag's clips as a
labels file, so eval_itw.py can score only those clips; the EER in its JSON is then the dev-half
EER. Do not run this script on such dev-only scores: it would split the dev half again.

  python scripts/half_eer.py --labels in_the_wild_labels.txt --tags clean_4s --dev_labels_out itw_dev_half.txt
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from scripts.eval_itw import read_labels  # noqa: E402
from scripts.summarize import bona_spoof, load_scores, split  # noqa: E402
from voiceguard.metrics import eer  # noqa: E402


def halves(scores, labels):
    names = sorted(n for n in scores if n in labels)
    return split(names, labels)


def half_eers(scores, labels, test=False):
    dev, rest = halves(scores, labels)
    parts = (("dev", dev), ("test", rest)) if test else (("dev", dev),)
    out = {half: float(eer(*bona_spoof(scores, part, labels))[0]) for half, part in parts}
    out["n_dev"] = len(dev)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--tags", nargs="+", required=True, help="score files <scores_dir>/<tag>.txt")
    ap.add_argument("--scores_dir", default="results/scores")
    ap.add_argument("--test", action="store_true", help="also compute the test half (final run only)")
    ap.add_argument("--dev_labels_out", help="write the dev half of the first tag's clips as a labels file")
    ap.add_argument("--test_labels_out", help="write the test half of the first tag's clips as a labels file (names only)")
    ap.add_argument("--out", help="optional JSON output")
    args = ap.parse_args()
    labels = read_labels(args.labels)
    scores = {t: load_scores(os.path.join(args.scores_dir, t + ".txt")) for t in args.tags}
    res = {t: half_eers(s, labels, args.test) for t, s in scores.items()}
    for t, r in res.items():
        print(f"{t}: dev {100 * r['dev']:.2f}% (n={r['n_dev']})" + (f"  test {100 * r['test']:.2f}%" if args.test else ""))
    for which, path in ((0, args.dev_labels_out), (1, args.test_labels_out)):
        if path:
            part = halves(scores[args.tags[0]], labels)[which]
            with open(path, "w") as f:
                f.writelines(f"{n} {'bonafide' if labels[n] else 'spoof'}\n" for n in part)
            print(f"wrote {len(part)} {'dev' if which == 0 else 'test'}-half clips to {path}")
    if args.out:
        with open(args.out, "w") as f:
            json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
