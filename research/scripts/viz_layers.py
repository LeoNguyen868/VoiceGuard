"""Dump what the original detector sees for one bona fide and one spoofed clip, for figures.

For each clip (cropped or tiled to --seconds, the system window) the output .npz holds:
  layers   (L+1) x 1024 x T  float16  state after the CNN (index 0) and after each Transformer
                                       layer 1..L, passed through the encoder's final layer norm,
                                       i.e. exactly the input a head would get from an encoder cut
                                       after that layer (index L = the real classifier input)
  strips   7 x 128 x T                output of each nested Res2Net block of the Nes2Net-X head
  head_in  1024 x T                   concat(strips, untouched last group) after BN + ReLU
  pooled   1024                       time mean of head_in
  contrib  1024                       pooled * (w_bona - w_spoof): per-channel push towards bona fide
  logits   2, score (logit 1, the score used everywhere in the project), wav (float32)

Clip choice: pass --real and --fake, or let the script pick a pair whose lengths are within
--min_s..--max_s and whose base-model scores (an existing score file) are correctly on their side
of the EER threshold and closest to the median score of their class (typical, not extreme examples).
Labels come from ITW meta.csv (--meta, then the pair is from one speaker) or from a 'name label'
file (--labels, no speaker information, so the pair may come from any speakers).

  python scripts/viz_layers.py --ckpt ckpt/nes2netx_itw_vg.pt --data_dir <ITW> \
      --labels <ITW_labels.txt> --scores results/scores/clean_full.txt --out results/viz_layers.npz
"""
import argparse
import csv
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from voiceguard.audio import SR, load_audio, repeat_pad  # noqa: E402
from voiceguard.model import load_detector  # noqa: E402


def eer_threshold(bona, spoof):
    ts = np.sort(np.concatenate([bona, spoof]))
    frr = np.searchsorted(np.sort(bona), ts, side="left") / len(bona)
    far = 1 - np.searchsorted(np.sort(spoof), ts, side="left") / len(spoof)
    return float(ts[np.argmin(np.abs(frr - far))])


def read_rows(meta, labels):
    """(stem, file, speaker, bona) rows from ITW meta.csv, or from a 'name label' file (speaker "")."""
    rows = []
    if meta:
        with open(meta) as f:
            for r in csv.DictReader(f):
                lab = r["label"].strip().lower().replace("-", "").replace(" ", "")
                rows.append((os.path.splitext(r["file"])[0], r["file"], r["speaker"],
                             int(lab == "bonafide")))
    else:
        with open(labels) as f:
            for line in f:
                name, lab = line.split()
                rows.append((name, name + ".wav", "", int(lab.lower() == "bonafide")))
    return rows


def pick_pair(data_dir, rows, scores_path, min_s, max_s, depth=2000):
    scores = {}
    with open(scores_path) as f:
        for line in f:
            k, v = line.split()
            scores[k] = float(v)
    rows = [r for r in rows if r[0] in scores]
    bona = np.array([scores[r[0]] for r in rows if r[3] == 1])
    spoof = np.array([scores[r[0]] for r in rows if r[3] == 0])
    thr = eer_threshold(bona, spoof)
    med = {1: float(np.median(bona)), 0: float(np.median(spoof))}
    best = {}
    for stem, file, spk, lab in rows:
        s = scores[stem]
        if (s > thr) != bool(lab):
            continue
        dur = os.path.getsize(os.path.join(data_dir, file))  # cheap pre-filter, decode later
        best.setdefault(spk, {}).setdefault(lab, []).append((abs(s - med[lab]), stem, file, dur))
    cands = []
    for spk, d in best.items():
        if 0 in d and 1 in d:
            for lab in (0, 1):
                d[lab].sort()
            cands.append((d[0][0][0] + d[1][0][0], spk, d))
    cands.sort()
    for _, spk, d in cands:
        pair = {}
        for lab in (1, 0):
            for _, stem, file, _ in d[lab][:depth]:
                n = len(load_audio(os.path.join(data_dir, file))) / SR
                if min_s <= n <= max_s:
                    pair[lab] = os.path.join(data_dir, file)
                    break
        if len(pair) == 2:
            return pair[1], pair[0], spk, thr
    raise SystemExit("no speaker with a usable bona fide / spoof pair")


@torch.no_grad()
def dump(model, wav):
    x = torch.from_numpy(wav)[None]
    enc = model.ssl.model
    out = enc(x, output_hidden_states=True)
    hs = out.hidden_states
    ln = enc.encoder.layer_norm
    L = len(hs) - 1
    # transformers appends the final layer norm's output as the last hidden state (stable layer norm)
    assert torch.equal(hs[L], out.last_hidden_state)
    layers = [ln(h) for h in hs[:L]] + [hs[L]]
    feats = layers[-1].transpose(1, 2)  # 1 x 1024 x T, classifier input

    b = model.backend
    spx = torch.split(feats, b.C, 1)
    strips = []
    for i in range(b.Nes_ratio - 1):
        sp = spx[i] if i == 0 else sp + spx[i]
        sp = b.bns[i](b.relu(b.Build_in_Res2Nets[i](sp)))
        strips.append(sp)
    head_in = b.relu(b.bn(torch.cat(strips + [spx[-1]], 1)))
    pooled = head_in.mean(-1)
    logits = b.fc(pooled)
    ref = model(x)
    assert torch.allclose(ref, logits, atol=1e-4), (ref, logits)
    w = b.fc.weight
    return dict(
        layers=torch.stack([h[0].T for h in layers]).numpy().astype(np.float16),
        strips=torch.stack([s[0] for s in strips]).numpy().astype(np.float16),
        head_in=head_in[0].numpy().astype(np.float16),
        pooled=pooled[0].numpy(),
        contrib=(pooled[0] * (w[1] - w[0])).numpy(),
        logits=logits[0].numpy(),
        score=float(logits[0, 1]),
        wav=wav,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--real")
    ap.add_argument("--fake")
    ap.add_argument("--data_dir")
    ap.add_argument("--meta", help="ITW meta.csv (file,speaker,label): the pair is from one speaker")
    ap.add_argument("--labels", help="'name label' file (bonafide | deepfake), used without --meta")
    ap.add_argument("--scores")
    ap.add_argument("--min_s", type=float, default=4.0)
    ap.add_argument("--max_s", type=float, default=7.0)
    ap.add_argument("--seconds", type=float, default=4.0)
    ap.add_argument("--out", default="results/viz_layers.npz")
    a = ap.parse_args()

    speaker, thr = "", float("nan")
    if not (a.real and a.fake):
        if not (a.meta or a.labels):
            ap.error("pass --real and --fake, or --meta / --labels to pick a pair")
        a.real, a.fake, speaker, thr = pick_pair(a.data_dir, read_rows(a.meta, a.labels), a.scores,
                                                 a.min_s, a.max_s)
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    model, info = load_detector(a.ckpt, "cpu")
    n = int(a.seconds * SR)
    res = {}
    for tag, path in (("real", a.real), ("fake", a.fake)):
        d = dump(model, repeat_pad(load_audio(path), n))
        for k, v in d.items():
            res[f"{tag}_{k}"] = v
        res[f"{tag}_path"] = os.path.basename(path)
        print(f"{tag}: {os.path.basename(path)} score {d['score']:+.3f}")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.savez_compressed(a.out, speaker=speaker, eer_threshold=thr, seconds=a.seconds,
                        source=str(info.get("source")), **res)
    print(f"speaker {speaker!r}, EER threshold {thr:.3f}; wrote {a.out} "
          f"({os.path.getsize(a.out) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
