"""Score In-the-Wild (or any labelled folder) under a channel and a duration condition.

Example (GPU machine):
  python scripts/eval_itw.py --ckpt ckpt/nes2netx_itw_vg.pt --data_dir ../Nes2Net/data/in_the_wild \
      --labels ../Nes2Net/data/in_the_wild_labels.txt --channel g711u --duration full --tag g711u_full

Outputs results/scores/<tag>.txt ("file score") and results/<tag>.json (EER, 95% CI, minDCF,
thresholds, throughput). An interrupted run resumes from the existing score file.
--cache_dir stores the channel-processed fixed-length clips once (float32, about 8 GB per
channel for In-the-Wild at 4 s), so later models are scored without decoding or ffmpeg.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from voiceguard.audio import crop_duration, load_audio  # noqa: E402
from voiceguard.channel import apply_channel  # noqa: E402
from voiceguard.metrics import summarize  # noqa: E402
from voiceguard.model import build_random_detector, load_detector  # noqa: E402


def read_labels(path):
    """'name label' lines (label: bonafide | spoof | deepfake) or ITW meta.csv (file,speaker,label)."""
    labels = {}
    with open(path, encoding="utf-8") as f:
        if path.endswith(".csv"):
            next(f)
            for line in f:
                file, _, lab = line.strip().rsplit(",", 2)
                labels[os.path.splitext(file)[0]] = int(lab.strip().lower() in ("bona-fide", "bonafide"))
        else:
            for line in f:
                parts = line.split()
                if len(parts) >= 2:
                    labels[parts[0]] = int(parts[-1].lower() in ("bonafide", "bona-fide"))
    return labels


def pick_subset(names, labels, n, seed):
    """Stratified random subset of n files (same bona fide/spoof ratio), fixed seed."""
    if not n or n >= len(names):
        return names
    rng = np.random.default_rng(seed)
    bona = [x for x in names if labels[x] == 1]
    spoof = [x for x in names if labels[x] == 0]
    nb = round(n * len(bona) / len(names))
    keep = set(rng.choice(bona, nb, replace=False)) | set(rng.choice(spoof, n - nb, replace=False))
    return [x for x in names if x in keep]


class Clips(Dataset):
    def __init__(self, data_dir, names, ext, channel, duration):
        self.data_dir, self.names, self.ext = data_dir, names, ext
        self.channel, self.duration = channel, duration

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        wav = load_audio(os.path.join(self.data_dir, self.names[i] + self.ext[self.names[i]]))
        wav = apply_channel(wav, self.channel)
        wav = crop_duration(wav, self.duration)
        return torch.from_numpy(wav), self.names[i]


class Cached(Dataset):
    def __init__(self, array, rows, names):
        self.array, self.rows, self.names = array, rows, names

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return torch.from_numpy(np.array(self.array[self.rows[i]])), self.names[i]


def cached(args, names, ext, todo):
    """Memory-mapped cache of all clips of one (channel, duration), built on first use."""
    os.makedirs(args.cache_dir, exist_ok=True)
    base = os.path.join(args.cache_dir, f"{os.path.basename(os.path.normpath(args.data_dir))}_{args.channel}_{args.duration}s")
    if not os.path.exists(base + ".done"):
        n = int(round(float(args.duration) * 16000))
        arr = np.lib.format.open_memmap(base + ".npy", mode="w+", dtype=np.float32, shape=(len(names), n))
        loader = DataLoader(Clips(args.data_dir, names, ext, args.channel, args.duration),
                            batch_size=64, shuffle=False, num_workers=args.num_workers)
        i = 0
        for x, _ in tqdm(loader, desc=f"cache {args.channel}"):
            arr[i:i + len(x)] = x.numpy()
            i += len(x)
        arr.flush()
        with open(base + ".json", "w") as f:
            json.dump(names, f)
        open(base + ".done", "w").close()
    with open(base + ".json") as f:
        index = {k: i for i, k in enumerate(json.load(f))}
    missing = [k for k in todo if k not in index]
    if missing:
        raise ValueError(f"{len(missing)} files are not in the cache {base}; delete it to rebuild")
    return Cached(np.load(base + ".npy", mmap_mode="r"), [index[k] for k in todo], todo)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", help="converted checkpoint (scripts/convert_checkpoint.py)")
    ap.add_argument("--random", action="store_true", help="random weights: pipeline dry run only")
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--channel", default="none")
    ap.add_argument("--duration", default="full", help="'full' or seconds, e.g. 4")
    ap.add_argument("--subset", type=int, default=0, help="stratified subset size, 0 = all")
    ap.add_argument("--seed", type=int, default=2026)
    prec = ap.add_mutually_exclusive_group()
    prec.add_argument("--fp16", action="store_true")
    prec.add_argument("--bf16", action="store_true",
                      help="BF16 autocast: FP16 speed with FP32 range, for heads whose activations overflow FP16")
    ap.add_argument("--int8", action="store_true", help="dynamic INT8 on nn.Linear (CPU only)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--batch_size", type=int, default=16, help="used when duration is fixed")
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--out_dir", default="results")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--cache_dir", help="cache of channel-processed clips (fixed duration only)")
    args = ap.parse_args()

    labels = read_labels(args.labels)
    ext = {}
    for f in os.listdir(args.data_dir):
        stem, e = os.path.splitext(f)
        if e.lower() in (".wav", ".flac", ".mp3", ".ogg") and stem in labels:
            ext[stem] = e
    names = pick_subset(sorted(ext), labels, args.subset, args.seed)

    os.makedirs(os.path.join(args.out_dir, "scores"), exist_ok=True)
    score_path = os.path.join(args.out_dir, "scores", f"{args.tag}.txt")
    done = {}
    if os.path.exists(score_path):
        with open(score_path) as f:
            for line in f:
                k, v = line.split()
                done[k] = float(v)
    todo = [x for x in names if x not in done]
    print(f"{len(names)} files ({len(done)} already scored), channel={args.channel}, "
          f"duration={args.duration}, device={args.device}, fp16={args.fp16}, bf16={args.bf16}")

    if args.random:
        model, info = build_random_detector(args.device), {"random_weights": True}
    else:
        model, info = load_detector(args.ckpt, args.device)
    if args.int8:
        assert args.device == "cpu", "dynamic INT8 runs on CPU only"
        model = torch.ao.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8).eval()
    fixed = args.duration != "full"
    dataset = Clips(args.data_dir, todo, ext, args.channel, args.duration)
    if args.cache_dir and fixed:
        dataset = cached(args, names, ext, todo)
    loader = DataLoader(dataset, batch_size=args.batch_size if fixed else 1, shuffle=False,
                        num_workers=0 if args.cache_dir and fixed else args.num_workers)
    use_amp = (args.fp16 or args.bf16) and args.device.startswith("cuda")
    amp_dtype = torch.bfloat16 if args.bf16 else torch.float16
    t0 = time.time()
    with open(score_path, "a") as fh, torch.no_grad():
        for x, ids in tqdm(loader, desc=args.tag):
            with torch.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                out = model(x.to(args.device))
            for k, s in zip(ids, out[:, 1].float().cpu().numpy()):
                fh.write(f"{k} {s}\n")
                done[k] = float(s)
    elapsed = time.time() - t0
    assert not model.training, "model switched to train mode during evaluation"

    bona = np.array([done[k] for k in names if labels[k] == 1])
    spoof = np.array([done[k] for k in names if labels[k] == 0])
    res = summarize(bona, spoof, n_boot=args.n_boot)
    res.update(tag=args.tag, channel=args.channel, duration=args.duration, subset=args.subset,
               seed=args.seed, fp16=args.fp16, bf16=args.bf16, int8=args.int8, device=args.device,
               gpu=torch.cuda.get_device_name(0) if args.device.startswith("cuda") else None,
               model=info, files_scored_this_run=len(todo),
               seconds_this_run=round(elapsed, 1),
               files_per_second=round(len(todo) / elapsed, 2) if todo and elapsed else None)
    with open(os.path.join(args.out_dir, f"{args.tag}.json"), "w") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    lo, hi = res["eer_ci95"]
    ci = f" [{100 * lo:.2f}, {100 * hi:.2f}]" if lo is not None else ""
    print(f"{args.tag}: EER {100 * res['eer']:.3f}%{ci}  minDCF {res['min_dcf_asv5']:.4f}  "
          f"FAR@FRR1% {100 * res['far_at_frr1']:.2f}%")


if __name__ == "__main__":
    main()
