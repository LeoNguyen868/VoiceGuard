"""Probe the training codec path inside a real DataLoader worker (spawn on Windows), 1 worker.

TrainSet with codec_p=1 and RawBoost on, as in training. random_channel is wrapped inside the worker so that
every pool entry is exercised (incl. Opus 6/8k, MP3 16k): it builds the encoder args from the real TRAIN_POOL
with a fixed bitrate, calls the real encode_decode, and logs length before fix_length, RMS and the best
normalized cross-correlation with its input (the clean crop after RawBoost). An output shorter than the
input, later zero-padded by fix_length, would be a bug.
  python scripts/probe_train_codecs.py --la_root ../Nes2Net/data/asvspoof2019/LA --nes2net ../Nes2Net \
      --out results/codec_probe_train_windows.json
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import scripts.train as T  # noqa: E402
from voiceguard import channel as C  # noqa: E402
from voiceguard.rawboost import RawBoost  # noqa: E402

SCHEDULE = [("nb8k", None), ("g711u", None), ("g711a", None), ("gsm", None)] + \
           [("opus", b) for b in (6, 8, 12, 16, 24)] + [("mp3", b) for b in (16, 24, 32, 48, 64)]
LOG = []
COUNT = [0]


class Fixed:
    def __init__(self, v):
        self.v = v

    def choice(self, _):
        return self.v


def best_corr(a, b, max_lag=3000):
    n = len(a) + len(b)
    fa, fb = np.fft.rfft(a, n), np.fft.rfft(b, n)
    xc = np.fft.irfft(fa * np.conj(fb), n)
    lags = np.r_[np.arange(0, max_lag + 1), np.arange(-max_lag, 0)]
    vals = xc[lags]
    k = int(np.argmax(np.abs(vals)))
    return float(vals[k] / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12)), int(lags[k])


def probed_random_channel(wav, rng, pool=tuple(C.TRAIN_POOL)):
    name, br = SCHEDULE[COUNT[0] % len(SCHEDULE)]
    COUNT[0] += 1
    enc, dec_in = C.TRAIN_POOL[name](Fixed(br))
    out = C.encode_decode(wav, enc, dec_in)
    corr, lag = best_corr(out, wav)
    LOG.append(dict(codec=name, kbps=br, len_in=len(wav), len_out=len(out),
                    rms_in_db=round(20 * np.log10(np.sqrt((wav ** 2).mean()) + 1e-9), 1),
                    rms_out_db=round(20 * np.log10(np.sqrt((out ** 2).mean()) + 1e-9), 1),
                    corr=round(corr, 3), lag=lag))
    return out, name


def worker_init(_):
    T.random_channel = probed_random_channel  # TrainSet looks the name up in scripts.train at call time


class Probe(T.TrainSet):
    def __getitem__(self, i):
        LOG.clear()
        x, y = super().__getitem__(i)
        tail = int(np.argmax(x.numpy()[::-1] != 0))  # exact zeros at the end
        rec = dict(LOG[0]) if LOG else {}
        rec.update(item=i, trailing_zeros=tail, final_len=len(x))
        return json.dumps(rec)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--la_root", required=True)
    ap.add_argument("--nes2net", required=True, help="for RawBoost.py")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    items = T.stratified(T.read_protocol(args.la_root, "train"), args.n, 2026)
    ds = Probe(items, RawBoost(args.nes2net), 1.0, tuple(C.TRAIN_POOL))
    loader = DataLoader(ds, batch_size=None, shuffle=False, num_workers=1, worker_init_fn=worker_init)
    recs = [json.loads(r) for r in loader]
    with open(args.out, "w") as f:
        json.dump(recs, f, indent=1)
    print(f"pid main {os.getpid()}, {len(recs)} items, worker used: {all('codec' in r for r in recs)}")
    print("codec kbps  n  len_out(min..max)  short>10ms  trailing0(max)  rms_in  rms_out  corr(min/median)  lag")
    for name, br in SCHEDULE:
        rs = [r for r in recs if r.get("codec") == name and r.get("kbps") == br]
        if not rs:
            continue
        lo = [r["len_out"] for r in rs]
        short = sum(r["len_out"] < r["len_in"] - 160 for r in rs)
        print(f"{name:5s} {str(br):4s} {len(rs):2d}  {min(lo)}..{max(lo)}  {short}  {max(r['trailing_zeros'] for r in rs)}  "
              f"{np.median([r['rms_in_db'] for r in rs]):6.1f}  {np.median([r['rms_out_db'] for r in rs]):6.1f}  "
              f"{min(r['corr'] for r in rs):.3f}/{np.median([r['corr'] for r in rs]):.3f}  "
              f"{sorted({r['lag'] for r in rs})}")


if __name__ == "__main__":
    torch.set_num_threads(1)
    main()
