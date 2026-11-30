"""Score a detector and a truncated copy of it in one pass, under one channel and one or more durations.

The truncated detector (e.g. control_L14_head) keeps the first L Transformer layers of the full
detector's encoder, frozen, with its own classifier. Its encoder is therefore the first L layers of the
full one, and what it passes to its classifier equals hidden state L of the full encoder after the final
layer norm (the identity tested by test_layer_stats_matches_early_exit). Running the full encoder once
and reading both outputs costs 24 layers per clip instead of 24 + L. The script refuses to run if the
two checkpoints' encoders differ in any shared tensor.

Each clip is read and passed through the channel once; every requested duration ('full' and/or a number
of seconds, e.g. 4) is cut from that same processed clip, exactly as eval_itw.py does (codec on the whole
clip, then the first N seconds, tiled if shorter). Reading and ffmpeg run in a thread pool inside this
process (ffmpeg is a separate process, so threads run it in parallel without one Python copy per
worker), which keeps RAM low.

Full-length clips are batched without padding: the CNN feature encoder of XLS-R has no padding, so a
clip of L samples gives frames(L) frames that depend only on its first needed(frames(L)) samples. Each
clip is cut to those samples (the tail no frame reads is dropped, which changes nothing), clips are
sorted by duration, and clips with the same number of frames in a window of --chunk consecutive clips
form one batch (at most --max_frames frames in total). Scores equal one-clip-at-a-time scoring up to
floating-point rounding. --group 1 turns this off.

Outputs, per model and duration, the same files as eval_itw.py: results/scores/<tag>.txt and
results/<tag>.json, with tag = <prefix><channel>_<full|Ns> (channel 'none' is written 'clean').
--subset and --seed pick the same clips as eval_itw.py. An interrupted run resumes; a score file that
already holds some of the clips still to score (e.g. from an earlier eval_itw.py run) stops the script.

  python scripts/eval_shared.py --ckpt ckpt/nes2netx_itw_vg.pt --ckpt_trunc ckpt/control_L14_head.pt \\
      --data_dir ITW --labels LABELS --channel opus12 --durations full --fp16 \\
      --prefix "" --prefix_trunc control_L14_head_
"""
import argparse
import json
import os
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from scripts.eval_itw import pick_subset, read_labels  # noqa: E402
from voiceguard.audio import crop_duration, load_audio  # noqa: E402
from voiceguard.channel import apply_channel  # noqa: E402
from voiceguard.metrics import summarize  # noqa: E402
from voiceguard.model import load_detector  # noqa: E402


def check_shared(full, trunc):
    """Number of shared encoder tensors; raises if any differs or the truncated one is not shallower."""
    if trunc.ssl.num_layers >= full.ssl.num_layers:
        raise ValueError(f"--ckpt_trunc has {trunc.ssl.num_layers} layers, --ckpt {full.ssl.num_layers}")
    a, b = full.ssl.model.state_dict(), trunc.ssl.model.state_dict()
    missing = [k for k in b if k not in a]
    differ = [k for k in b if k in a and not torch.equal(a[k].cpu(), b[k].cpu())]
    if missing or differ:
        raise ValueError(f"encoders are not shared: {len(missing)} tensors missing, {len(differ)} differ, "
                         f"e.g. {(missing + differ)[:3]}")
    return len(b)


@torch.no_grad()
def shared_scores(full, trunc, x):
    """Bona fide scores (logit column 1) of both detectors from one pass of the full encoder."""
    enc = full.ssl.model
    out = enc(x, output_hidden_states=True)
    h = trunc.ssl.model.encoder.layer_norm(out.hidden_states[trunc.ssl.num_layers])
    s_full = full.backend(out.last_hidden_state.transpose(1, 2))[:, 1]
    s_trunc = trunc.backend(h.transpose(1, 2))[:, 1]
    return s_full.float().cpu().numpy(), s_trunc.float().cpu().numpy()


def prepared(names, load, threads, prefetch):
    """Yield (name, result of load(name)) in order, computed ahead in a thread pool."""
    with ThreadPoolExecutor(threads) as ex:
        it, queue = iter(names), deque()
        for n in names[:prefetch]:
            queue.append((n, ex.submit(load, n)))
            next(it)
        while queue:
            n, fut = queue.popleft()
            nxt = next(it, None)
            if nxt is not None:
                queue.append((nxt, ex.submit(load, nxt)))
            yield n, fut.result()


def conv_spec(cfg):
    return list(zip(cfg.conv_kernel, cfg.conv_stride))


def frames(n_samples, spec):
    for k, st in spec:
        n_samples = (n_samples - k) // st + 1
    return n_samples


def needed(n_frames, spec):
    """Fewest samples that give n_frames frames: exactly the samples the frames read."""
    for k, st in reversed(spec):
        n_frames = (n_frames - 1) * st + k
    return n_frames


def tag_of(prefix, channel, duration):
    return f"{prefix}{'clean' if channel == 'none' else channel}_{'full' if duration == 'full' else f'{duration}s'}"


def read_scores(path):
    out = {}
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                k, v = line.split()
                out[k] = float(v)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="full detector")
    ap.add_argument("--ckpt_trunc", required=True, help="detector with a truncated copy of the same frozen encoder")
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--channel", default="none")
    ap.add_argument("--durations", nargs="+", default=["full"], help="'full' and/or seconds, e.g. full 4")
    ap.add_argument("--prefix", default="", help="tag prefix of the full detector")
    ap.add_argument("--prefix_trunc", required=True, help="tag prefix of the truncated detector")
    ap.add_argument("--subset", type=int, default=0)
    ap.add_argument("--seed", type=int, default=2026)
    prec = ap.add_mutually_exclusive_group()
    prec.add_argument("--fp16", action="store_true")
    prec.add_argument("--bf16", action="store_true")
    ap.add_argument("--batch_size", type=int, default=16, help="for fixed durations; full length runs one clip at a time")
    ap.add_argument("--threads", type=int, default=8, help="threads for reading and ffmpeg")
    ap.add_argument("--prefetch", type=int, default=64)
    ap.add_argument("--group", type=int, default=32, help="max clips per full-length batch, 1 = one at a time")
    ap.add_argument("--chunk", type=int, default=256, help="clips (sorted by duration) grouped together")
    ap.add_argument("--max_frames", type=int, default=12000, help="max encoder frames in one full-length batch")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out_dir", default="results")
    ap.add_argument("--n_boot", type=int, default=1000)
    args = ap.parse_args()

    labels = read_labels(args.labels)
    ext = {}
    for f in os.listdir(args.data_dir):
        stem, e = os.path.splitext(f)
        if e.lower() in (".wav", ".flac", ".mp3", ".ogg") and stem in labels:
            ext[stem] = e
    names = pick_subset(sorted(ext), labels, args.subset, args.seed)

    full, info_f = load_detector(args.ckpt, args.device)
    trunc, info_t = load_detector(args.ckpt_trunc, args.device)
    n_shared = check_shared(full, trunc)

    os.makedirs(os.path.join(args.out_dir, "scores"), exist_ok=True)
    tags = {(m, d): tag_of(p, args.channel, d) for d in args.durations
            for m, p in (("full", args.prefix), ("trunc", args.prefix_trunc))}
    paths = {k: os.path.join(args.out_dir, "scores", t + ".txt") for k, t in tags.items()}
    scores = {k: read_scores(p) for k, p in paths.items()}
    done = set(names).intersection(*[set(s) for s in scores.values()])
    todo = [n for n in names if n not in done]
    if args.group > 1 and "full" in args.durations:  # similar lengths arrive together
        import soundfile as sf
        todo.sort(key=lambda n: sf.info(os.path.join(args.data_dir, n + ext[n])).frames)
    for k, s in scores.items():
        clash = set(todo) & set(s)
        if clash:
            sys.exit(f"{paths[k]} already holds {len(clash)} of the clips to score; remove it or change the prefix")
    print(f"{len(names)} files ({len(done)} already scored), channel={args.channel}, durations={args.durations}, "
          f"{n_shared} shared encoder tensors, layers {full.ssl.num_layers}/{trunc.ssl.num_layers}, "
          f"device={args.device}, fp16={args.fp16}, bf16={args.bf16}")

    def load(n):
        wav = apply_channel(load_audio(os.path.join(args.data_dir, n + ext[n])), args.channel)
        return {d: crop_duration(wav, d) for d in args.durations}

    use_amp = (args.fp16 or args.bf16) and args.device.startswith("cuda")
    amp_dtype = torch.bfloat16 if args.bf16 else torch.float16
    handles = {k: open(p, "a") for k, p in paths.items()}
    batches = {d: [] for d in args.durations if d != "full"}

    def run(d, items):
        x = torch.from_numpy(np.stack([w for _, w in items])).to(args.device)
        with torch.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            s_full, s_trunc = shared_scores(full, trunc, x)
        for (n, _), a, b in zip(items, s_full, s_trunc):
            for m, v in (("full", a), ("trunc", b)):
                handles[(m, d)].write(f"{n} {v}\n")
                scores[(m, d)][n] = float(v)

    spec = conv_spec(full.ssl.model.config)
    pending, n_full_batches = [], 0

    def flush_full():
        nonlocal n_full_batches
        by_len = {}
        for n, w in pending:
            f = frames(len(w), spec)
            by_len.setdefault(f, []).append((n, w[:needed(f, spec)] if f >= 1 else w))
        for f, items in by_len.items():
            size = max(1, min(args.group, args.max_frames // max(f, 1)))
            for i in range(0, len(items), size):
                run("full", items[i:i + size])
                n_full_batches += 1
        pending.clear()

    t0 = time.time()
    try:
        for n, wavs in tqdm(prepared(todo, load, args.threads, args.prefetch), total=len(todo), desc=args.channel):
            for d, w in wavs.items():
                if d == "full" and args.group > 1:
                    pending.append((n, w))
                    if len(pending) == args.chunk:
                        flush_full()
                elif d == "full":
                    run(d, [(n, w)])
                    n_full_batches += 1
                else:
                    batches[d].append((n, w))
                    if len(batches[d]) == args.batch_size:
                        run(d, batches[d])
                        batches[d] = []
        if pending:
            flush_full()
        for d, items in batches.items():
            if items:
                run(d, items)
    finally:
        for h in handles.values():
            h.close()
    elapsed = time.time() - t0
    assert not full.training and not trunc.training

    for (m, d), t in tags.items():
        s = scores[(m, d)]
        bona = np.array([s[k] for k in names if labels[k] == 1])
        spoof = np.array([s[k] for k in names if labels[k] == 0])
        res = summarize(bona, spoof, n_boot=args.n_boot)
        res.update(tag=t, channel=args.channel, duration=d, subset=args.subset, seed=args.seed, fp16=args.fp16,
                   bf16=args.bf16, device=args.device, shared_pass=True, shared_encoder_tensors=n_shared,
                   full_length_batches=n_full_batches if d == "full" else None, group=args.group,
                   model=info_f if m == "full" else info_t,
                   gpu=torch.cuda.get_device_name(0) if args.device.startswith("cuda") else None,
                   files_scored_this_run=len(todo), seconds_this_run=round(elapsed, 1),
                   files_per_second=round(len(todo) / elapsed, 2) if todo and elapsed else None)
        with open(os.path.join(args.out_dir, f"{t}.json"), "w") as f:
            json.dump(res, f, indent=2, ensure_ascii=False, default=str)
        print(f"{t}: EER {100 * res['eer']:.3f}%")


if __name__ == "__main__":
    main()
