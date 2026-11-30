"""Per-layer statistics of the frozen encoder, for layer-wise probing.

Every clip (the first 4 s, tiled if shorter, after a channel) goes through the XLS-R encoder once.
For each hidden state (the input of the first Transformer layer, then the output of every layer) the
mean and standard deviation over frames are stored, giving an N x (L+1) x 2D float16 array. Probing
which layers separate bona fide from spoof under each codec then takes seconds on CPU with
scripts/layer_probe.py, instead of one training run per idea.

Sources:
  --cache NPY      an In-the-Wild cache written by eval_itw.py (N x 64000 windows with the channel
                   already applied; clip names in the .json next to it)
  --la_root ROOT   ASVspoof 2019 LA: --split train|dev|eval, --channel applied here, --subset n
Outputs <out>.npy (features) and <out>.json (names, labels when known, number of layers, source).

  python scripts/layer_stats.py --ckpt ckpt/nes2netx_itw_vg.pt --cache CACHE/in_the_wild_gsm_4s.npy --out feats/itw_gsm
  python scripts/layer_stats.py --ckpt ckpt/nes2netx_itw_vg.pt --la_root data/LA --split train --out feats/la_train_none
The stable-layer-norm encoder of transformers returns the last hidden state after its final layer
norm and the others before it. That norm acts per frame, so it does not commute with pooling over
frames; it is applied here to the other states too. State l is then exactly what an encoder
truncated to l layers (load_detector num_layers=l) passes to the classifier: early exit at layer l.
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
from scripts.train import WIN, fix_length, read_protocol, stratified  # noqa: E402
from voiceguard.audio import repeat_pad  # noqa: E402
from voiceguard.channel import apply_channel  # noqa: E402
from voiceguard.model import load_detector  # noqa: E402


class LAClips(Dataset):
    """First 4 s (tiled if shorter) through one channel, as the dev set of train.py."""

    def __init__(self, items, channel):
        self.items, self.channel = items, channel

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        wav = apply_channel(repeat_pad(sf.read(self.items[i][0], dtype="float32")[0], WIN), self.channel)
        return torch.from_numpy(fix_length(wav, WIN)), i


class CacheClips(Dataset):
    def __init__(self, arr):
        self.arr = arr

    def __len__(self):
        return len(self.arr)

    def __getitem__(self, i):
        return torch.from_numpy(np.array(self.arr[i], dtype=np.float32)), i


@torch.no_grad()
def layer_stats(encoder, x, amp):
    """B x L samples -> B x (layers + 1) x 2D: per hidden state, mean and std over frames."""
    with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
        hidden = list(encoder(x, output_hidden_states=True).hidden_states)
        if encoder.config.do_stable_layer_norm:  # the last state already went through it
            hidden[:-1] = [encoder.encoder.layer_norm(h) for h in hidden[:-1]]
    h = torch.stack([s.float() for s in hidden], 1)  # B x (layers + 1) x T x D
    return torch.cat([h.mean(2), h.std(2)], -1).half().cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="VoiceGuard checkpoint; only its encoder is used")
    ap.add_argument("--cache", help="eval_itw.py cache (.npy of 4 s windows)")
    ap.add_argument("--la_root", help="ASVspoof 2019 LA root (instead of --cache)")
    ap.add_argument("--split", default="train", choices=["train", "dev", "eval"])
    ap.add_argument("--channel", default="none", help="channel for --la_root; the cache already has one")
    ap.add_argument("--subset", type=int, default=0, help="stratified subset of LA clips, 0 = all")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", required=True, help="output prefix: <out>.npy and <out>.json")
    args = ap.parse_args()
    if bool(args.cache) == bool(args.la_root):
        sys.exit("give exactly one of --cache and --la_root")

    if args.cache:
        arr = np.load(args.cache, mmap_mode="r")
        with open(os.path.splitext(args.cache)[0] + ".json") as f:
            names = json.load(f)
        labels, data = None, CacheClips(arr)
        source = dict(cache=os.path.abspath(args.cache))
    else:
        items = stratified(read_protocol(args.la_root, args.split), args.subset, args.seed)
        names = [os.path.splitext(os.path.basename(p))[0] for p, _ in items]
        labels = [lab for _, lab in items]
        data = LAClips(items, args.channel)
        source = dict(la_root=os.path.abspath(args.la_root), split=args.split, channel=args.channel, subset=args.subset)

    model, info = load_detector(args.ckpt, args.device)
    encoder = model.ssl.model.eval()
    n_states = encoder.config.num_hidden_layers + 1
    dim = 2 * encoder.config.hidden_size
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    feats = np.lib.format.open_memmap(args.out + ".npy", mode="w+", dtype=np.float16, shape=(len(names), n_states, dim))
    loader = DataLoader(data, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    amp = args.fp16 and args.device.startswith("cuda")
    t0 = time.time()
    for x, idx in loader:
        feats[idx.numpy()] = layer_stats(encoder, x.to(args.device), amp)
    feats.flush()
    with open(args.out + ".json", "w") as f:
        json.dump(dict(names=names, labels=labels, n_states=n_states, dim=dim, fp16=amp, ckpt=os.path.abspath(args.ckpt),
                       seconds=round(time.time() - t0, 1), **source), f)
    print(f"{len(names)} clips x {n_states} hidden states x {dim} -> {args.out}.npy in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
