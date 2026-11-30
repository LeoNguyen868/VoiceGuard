"""Score a model on a stratified subset of ASVspoof 2019 LA eval (attacks A07-A19) under several channels.

Question: unlike the 2019 LA dev set, is LA eval through codecs still far from saturated? If it is,
it can tune an alternative method without touching In-the-Wild. Every clip goes through every channel
(first 4 s, tiled if shorter, as for the dev set in train.py), so channels are compared on the same clips.
  python scripts/eval_la19.py --ckpt ckpt/codecaug_L24.pt --la_root $LA_ROOT --tag la19eval_codecaug_L24
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import soundfile as sf
import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from scripts.train import WIN, fix_length, stratified  # noqa: E402
from voiceguard.audio import repeat_pad  # noqa: E402
from voiceguard.channel import apply_channel  # noqa: E402
from voiceguard.metrics import summarize  # noqa: E402
from voiceguard.model import load_detector  # noqa: E402

PROTOCOL = "ASVspoof2019.LA.cm.eval.trl.txt"


def read_eval(la_root):
    """[(path, label)] and {path: attack}, label 1 = bona fide. Layout of the official LA.zip."""
    items, attack = [], {}
    with open(os.path.join(la_root, "ASVspoof2019_LA_cm_protocols", PROTOCOL)) as f:
        for line in f:
            parts = line.split()
            path = os.path.join(la_root, "ASVspoof2019_LA_eval", "flac", parts[1] + ".flac")
            items.append((path, int(parts[-1] == "bonafide")))
            attack[path] = parts[3]
    return items, attack


class Clips(Dataset):
    def __init__(self, items, channel):
        self.items, self.channel = items, channel

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, label = self.items[i]
        wav = apply_channel(repeat_pad(sf.read(path, dtype="float32")[0], WIN), self.channel)
        return torch.from_numpy(fix_length(wav, WIN)), label, i


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--la_root", required=True)
    ap.add_argument("--n", type=int, default=2000, help="stratified subset size (same clips for every model)")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--channels", nargs="+", default=["none", "g711u", "gsm", "opus12"])
    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--out_dir", default="results")
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()

    all_items, attack = read_eval(args.la_root)
    items = stratified(all_items, args.n, args.seed)
    model, info = load_detector(args.ckpt, args.device)
    use_amp = args.fp16 and args.device.startswith("cuda")
    os.makedirs(os.path.join(args.out_dir, "scores"), exist_ok=True)
    res = dict(tag=args.tag, ckpt=os.path.abspath(args.ckpt), trained=info.get("trained"), n=len(items),
               seed=args.seed, fp16=use_amp, attacks=sorted({attack[p] for p, _ in items}), channels={})
    t0 = time.time()
    for ch in args.channels:
        loader = DataLoader(Clips(items, ch), batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
        scores = np.zeros(len(items), dtype=np.float64)
        with torch.no_grad():
            for x, _, idx in loader:
                with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    out = model(x.to(args.device))
                scores[idx.numpy()] = out[:, 1].float().cpu().numpy()
        labels = np.array([lab for _, lab in items])
        with open(os.path.join(args.out_dir, "scores", f"{args.tag}_{ch}.txt"), "w") as f:
            for (path, _), s in zip(items, scores):
                f.write(f"{os.path.splitext(os.path.basename(path))[0]} {s}\n")
        res["channels"][ch] = summarize(scores[labels == 1], scores[labels == 0], n_boot=args.n_boot)
        r = res["channels"][ch]
        print(f"{ch:8s} EER {100 * r['eer']:.2f}% (CI {100 * r['eer_ci95'][0]:.2f}-{100 * r['eer_ci95'][1]:.2f}), "
              f"{r['n_bonafide']} bona fide / {r['n_spoof']} spoof", flush=True)
    res["seconds"] = round(time.time() - t0, 1)
    assert not model.training
    with open(os.path.join(args.out_dir, f"{args.tag}.json"), "w") as f:
        json.dump(res, f, indent=2, default=str)


if __name__ == "__main__":
    main()
