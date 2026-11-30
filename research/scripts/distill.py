"""Codec-aware distillation into a truncated encoder.

Teacher: the full checkpoint (24 layers + Nes2Net-X), frozen, on the clean clip.
Student: the same checkpoint truncated to --keep + --bridge Transformer layers. The CNN encoder, the
first --keep layers and the Nes2Net-X classifier stay frozen at the checkpoint's weights; only the
--bridge layers after them and the encoder's final layer norm are trained. The student sees a codec
copy of the clip (probability --codec_p, otherwise the clean clip) and learns to reproduce, frame by
frame, the teacher's classifier input (last layer after the final layer norm) and the teacher's
logits. No labels enter the loss, so the encoder cannot fit the ASVspoof 2019 LA labels, which is
what made codec augmentation fail on In-the-Wild, and the classifier is the original one.
The output is an ordinary truncated VoiceGuard checkpoint (num_layers = keep + bridge), so
eval_itw.py and the benchmarks read it directly.
--bridge_init next: the bridge starts from checkpoint layers keep..keep+bridge-1 (what truncation
keeps); last: from the checkpoint's last `bridge` layers, placed right after layer keep.
Frame-level targets need codecs that do not shift the signal in time. In channel.py, G.711, GSM and
Opus decode with zero lag and MP3 lags by 1105 samples, so MP3 is left out of the default pool.
Clips are drawn class-balanced (with replacement, one epoch = as many draws as clips): 2019 LA train
is about 10% bona fide, and codecs shifting bona fide scores towards spoof is the failure to fix.
--no_balance draws uniformly. Labels choose the sampling weights only; they never enter the loss.
Dev EER on a stratified 2019 LA dev subset (one fixed channel per clip, as train.py) is logged only
to spot a broken student; nothing is selected on it (the last epoch is kept).

  python scripts/distill.py --init ckpt/nes2netx_itw_vg.pt --la_root data/LA --tag distill_k12b2
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from scripts.train import DEV_CHANNELS, WIN, DevSet, evaluate, fix_length, read_protocol, stratified  # noqa: E402
from voiceguard.audio import repeat_pad  # noqa: E402
from voiceguard.channel import random_channel  # noqa: E402
from voiceguard.model import load_detector, save_detector  # noqa: E402

DEFAULT_POOL = ("nb8k", "g711u", "gsm", "opus")


def build_student(init, keep, bridge, bridge_init="next"):
    """Truncated copy of `init` with only the bridge layers and the final layer norm trainable."""
    student, info = load_detector(init, "cpu", num_layers=keep + bridge)
    if bridge_init == "last":
        teacher, _ = load_detector(init, "cpu")
        depth = len(teacher.ssl.model.encoder.layers)
        for j in range(bridge):
            src = teacher.ssl.model.encoder.layers[depth - bridge + j].state_dict()
            student.ssl.model.encoder.layers[keep + j].load_state_dict(src, strict=True)
        del teacher
    student.requires_grad_(False)
    for layer in student.ssl.model.encoder.layers[keep:]:
        layer.requires_grad_(True)
    student.ssl.model.encoder.layer_norm.requires_grad_(True)
    return student, info


def balanced_weights(labels):
    """Per-clip sampling weights that give each class the same total weight."""
    labels = np.asarray(labels)
    counts = np.bincount(labels, minlength=2)
    return torch.as_tensor(1.0 / counts[labels], dtype=torch.double)


def distill_loss(s_feat, t_feat, s_logit, t_logit, w_logit):
    """Features B x D x T (classifier input), logits B x 2. L1 + (1 - cosine over D), averaged over
    frames, plus w_logit * squared logit distance. Returns (loss, parts)."""
    s, t = s_feat.float(), t_feat.float()
    l1 = (s - t).abs().mean()
    cos = 1 - F.cosine_similarity(s, t, dim=1).mean()
    kd = ((s_logit.float() - t_logit.float()) ** 2).sum(1).mean()
    return l1 + cos + w_logit * kd, dict(l1=l1.item(), cos=cos.item(), kd=kd.item())


def step_outputs(teacher, student, clean, stud, amp_dtype):
    """Teacher on the clean clips (no gradient), student on its own input."""
    with torch.no_grad(), torch.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
        t_feat = teacher.features(clean)
        t_logit = teacher.backend(t_feat)
    with torch.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
        s_feat = student.features(stud)
        s_logit = student.backend(s_feat)
    return s_feat, t_feat, s_logit, t_logit


class DistillSet(Dataset):
    """Random 4 s crop -> (clean crop, student input). The student input is a codec copy with
    probability codec_p, else the clean crop. Labels are returned for logging only."""

    def __init__(self, items, codec_p, pool):
        self.items, self.codec_p, self.pool = items, codec_p, pool

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        rng = np.random.default_rng(int(torch.randint(2**31 - 1, ()).item()))
        path, label = self.items[i]
        wav = sf.read(path, dtype="float32")[0]
        if len(wav) > WIN:
            s = rng.integers(len(wav) - WIN + 1)
            wav = wav[s:s + WIN]
        else:
            wav = repeat_pad(wav, WIN)
        stud = random_channel(wav, rng, self.pool)[0] if rng.random() < self.codec_p else wav
        return torch.from_numpy(np.stack([fix_length(wav, WIN), fix_length(stud, WIN)])), label


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True, help="VoiceGuard checkpoint: teacher and student initialisation")
    ap.add_argument("--la_root", required=True, help="folder with ASVspoof2019_LA_train, _dev, _cm_protocols")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--keep", type=int, default=12, help="frozen Transformer layers taken from the checkpoint")
    ap.add_argument("--bridge", type=int, default=2, help="trained Transformer layers after them")
    ap.add_argument("--bridge_init", choices=["next", "last"], default="next")
    ap.add_argument("--codec_p", type=float, default=0.75, help="probability that the student input is a codec copy")
    ap.add_argument("--pool", nargs="+", default=list(DEFAULT_POOL), help="TRAIN_POOL names")
    ap.add_argument("--w_logit", type=float, default=0.1, help="weight of the logit term")
    ap.add_argument("--no_balance", action="store_true", help="draw clips uniformly instead of class-balanced")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--max_steps", type=int, default=0, help="stop after this many optimiser steps (smoke test)")
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--weight_decay", type=float, default=0.0)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--amp", choices=["bf16", "fp16", "none"], default="bf16")
    ap.add_argument("--dev_subset", type=int, default=2000)
    ap.add_argument("--train_subset", type=int, default=0, help="for smoke tests and the quick check")
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out_dir", default="ckpt")
    ap.add_argument("--results", default="results")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    cuda = args.device.startswith("cuda")
    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "none": None}[args.amp] if cuda else None
    scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype == torch.float16)

    teacher, info = load_detector(args.init, args.device)
    teacher.requires_grad_(False)
    depth = len(teacher.ssl.model.encoder.layers)
    if args.bridge < 1 or args.keep + args.bridge > depth:
        raise ValueError(f"need bridge >= 1 and keep + bridge <= {depth}")
    student, _ = build_student(args.init, args.keep, args.bridge, args.bridge_init)
    student.to(args.device).eval()  # no dropout anywhere; classifier BatchNorm keeps its statistics
    params = [p for p in student.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=args.lr, weight_decay=args.weight_decay)

    train_items = stratified(read_protocol(args.la_root, "train"), args.train_subset, args.seed)
    dev_items = stratified(read_protocol(args.la_root, "dev"), args.dev_subset, args.seed)
    persistent = args.num_workers > 0
    sampler = None if args.no_balance else WeightedRandomSampler(
        balanced_weights([lab for _, lab in train_items]), len(train_items), replacement=True,
        generator=torch.Generator().manual_seed(args.seed))
    train_loader = DataLoader(DistillSet(train_items, args.codec_p, tuple(args.pool)), batch_size=args.batch_size,
                              shuffle=sampler is None, sampler=sampler, drop_last=True, num_workers=args.num_workers,
                              persistent_workers=persistent, pin_memory=cuda)
    dev_loader = DataLoader(DevSet(dev_items), batch_size=args.batch_size * 2, shuffle=False,
                            num_workers=args.num_workers, persistent_workers=persistent)

    os.makedirs(args.results, exist_ok=True)
    log_path = os.path.join(args.results, f"distill_{args.tag}.json")
    ckpt_path = os.path.join(args.out_dir, f"{args.tag}.pt")
    n_train = sum(p.numel() for p in params)
    print(f"{args.tag}: student {args.keep} frozen + {args.bridge} trained layers ({args.bridge_init}), "
          f"{n_train / 1e6:.1f} M trainable, teacher {depth} layers; {len(train_items)} train / {len(dev_items)} dev "
          f"clips ({'uniform' if args.no_balance else 'class-balanced'}), codec_p {args.codec_p}, pool {args.pool}, "
          f"device {args.device}")

    dev_eer, per = evaluate(student, dev_loader, args.device, amp_dtype, len(DEV_CHANNELS))
    print(f"epoch 0 (truncated, untrained bridge): dev EER {100 * dev_eer:.2f}%  {per}")
    history = [dict(epoch=0, dev_eer=dev_eer, dev_eer_per_channel=per)]
    step, t_start = 0, time.time()
    for epoch in range(1, args.epochs + 1):
        student.eval()
        t0, sums, n_seen = time.time(), dict(loss=0.0, l1=0.0, cos=0.0, kd=0.0), 0
        opt.zero_grad(set_to_none=True)
        for i, (x, _) in enumerate(train_loader):
            x = x.to(args.device, non_blocking=True)
            s_feat, t_feat, s_logit, t_logit = step_outputs(teacher, student, x[:, 0], x[:, 1], amp_dtype)
            loss, parts = distill_loss(s_feat, t_feat, s_logit, t_logit, args.w_logit)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at epoch {epoch}, batch {i}: {parts}")
            scaler.scale(loss / args.accum).backward()
            b = len(x)
            sums["loss"] += loss.item() * b
            for k, v in parts.items():
                sums[k] += v * b
            n_seen += b
            if (i + 1) % args.accum == 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                step += 1
                if step == 1 or step % 200 == 0:
                    print(f"  epoch {epoch} step {step}: " + ", ".join(f"{k} {v / n_seen:.4f}" for k, v in sums.items())
                          + f", {n_seen / (time.time() - t0):.1f} clips/s", flush=True)
                if args.max_steps and step >= args.max_steps:
                    break
        dev_eer, per = evaluate(student, dev_loader, args.device, amp_dtype, len(DEV_CHANNELS))
        rec = dict(epoch=epoch, steps=step, **{f"train_{k}": v / max(n_seen, 1) for k, v in sums.items()},
                   dev_eer=dev_eer, dev_eer_per_channel=per, minutes=round((time.time() - t0) / 60, 1),
                   clips_per_s=round(n_seen / (time.time() - t0), 1))
        if cuda:
            rec["peak_gpu_mem_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
        history.append(rec)
        print(f"epoch {epoch}: loss {rec['train_loss']:.4f} (l1 {rec['train_l1']:.4f}, cos {rec['train_cos']:.4f}, "
              f"kd {rec['train_kd']:.4f}), dev EER {100 * dev_eer:.2f}%  {per}", flush=True)
        save_detector(student, ckpt_path, trained=dict(tag=args.tag, method="distill", epoch=epoch, dev_eer=dev_eer,
                                                       init=args.init, args=vars(args)))
        with open(log_path, "w") as f:
            json.dump(dict(tag=args.tag, args=vars(args), init_info=info, trainable_params=n_train, history=history,
                           ckpt=ckpt_path, hours=round((time.time() - t_start) / 3600, 2),
                           gpu=torch.cuda.get_device_name(0) if cuda else None), f, indent=2, default=str)
        if args.max_steps and step >= args.max_steps:
            break
    print(f"last epoch kept -> {ckpt_path}")


if __name__ == "__main__":
    main()
