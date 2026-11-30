"""Continue fine-tuning Nes2Net-X from the authors' In-the-Wild checkpoint on ASVspoof 2019 LA.

In-the-Wild stays out of training and model selection, so it remains an out-of-domain test.
The recipe follows Nes2Net/main_itw.py (Adam, lr 1e-6, weight decay 1e-4, weighted CE
[0.1, 0.9], RawBoost algo 8). Two additions:
  --codec_p     probability of passing a training clip through a random codec (TRAIN_POOL);
                0 gives the control run: same continued training, no codec augmentation.
  --num_layers  keep only the first K Transformer layers of the encoder (truncation).
--freeze_encoder trains the classifier only (the whole SSL encoder stays at the checkpoint's weights).
--grl A (off by default) adds domain-adversarial training against the codec (Ganin et al., JMLR 2016):
a codec classifier (two fully connected layers, 1024 hidden units, ReLU) sits on the classifier's
pooled features (the input of its last linear layer) behind a gradient reversal layer. It learns
which channel a training clip went through (clean or one name of --pool); the reversed gradient
pushes the pooled features to carry no codec information. Loss = CE + A * codec CE (A = 0.1 in Dao et
al. 2026 for an SSL countermeasure). The reversal coefficient follows the DANN schedule
2 / (1 + exp(-10 p)) - 1, p = training progress from 0 to 1, so the adversary acts weakly at first.
--grl_side bona applies the codec classifier to bona fide clips only (single-side adversarial
learning, Jia et al. CVPR 2020; Xie et al. Interspeech 2023): genuine speech is pushed to look the
same through every codec while spoofed speech is left free. It needs --codec_p > 0; the codec
classifier is not saved, so inference is unchanged.
Stability (added after the first GRL runs diverged: with BatchNorm frozen, the head could fool the
codec classifier by inflating its pooled features, codec loss ~1e22): --grl_norm layernorm puts a
LayerNorm at the codec classifier's input, so the feature scale cannot change its loss (the papers
closest to this setup normalise their heads: BatchNorm in Dao et al. 2026, weight normalisation "to
maintain the stability" in Xie et al. 2023; BatchNorm is unusable with micro-batches of 4 and
single-clip bona fide batches, LayerNorm is its per-clip counterpart). --grl_clip G clips the global
gradient norm at G. The mean L2 norm of the pooled features is logged; the run stops with an error,
its log marked diverged, when over a 200-step window that norm exceeds 10 times its first-window
value or the codec loss exceeds 100.
--extra_items LIST adds labelled clips of both classes ("path bonafide|spoof" per line, e.g. the
ASVspoof 5 training partition) to 2019 LA train, with the CE weights set from the class counts as for
--extra_bona.
--extra_bona LIST adds bona fide clips (one audio path per line, e.g. Common Voice recorded on many
devices) to 2019 LA train. The CE weights are then set from the class counts, w_bona = n_spoof / n and
w_spoof = n_bona / n, which for 2019 LA alone is the usual [0.1, 0.9] up to rounding.
--bn_recalib N re-estimates the classifier's BatchNorm statistics before training, on N random training
batches of RECALIB_BS clips with the same crop, RawBoost and codec augmentation as training (no
gradients, plain average over the batches, as adabn.py). Meant for --num_layers with --freeze_bn: the
checkpoint's statistics were estimated on the output of all 24 layers, so a truncated encoder feeds the
classifier features they do not describe, and test-time adaptation of those statistics (adabn.py) would
then also undo this mismatch, not only the change of domain. It follows the post-statistics of BN of
universally slimmable networks (Yu and Huang, ICCV 2019, sec. 3.2): sub-networks of different widths have
different feature means and variances, so each needs its own statistics, computed as exact averages
over a random subset of training samples (1k images suffice there). They compute them after training;
here they are computed before training the classifier and then kept fixed. It runs on its own loader
inside a forked RNG, so the training batches stay exactly those of the run without it.
Model selection (--select dev): lowest EER on a fixed stratified subset of 2019 LA dev, where each
clip goes through one fixed condition among DEV_CHANNELS. AMR-NB, AMR-WB and G.722 are in neither
training nor selection, so the In-the-Wild results on them measure unseen codecs.
--select last trains all --epochs without early stopping and keeps the last epoch. The dev set is
saturated for the In-the-Wild checkpoint (per-condition EER 0 at epoch 0, pooled EER moving by about
one clip between epochs), so selecting on it mostly picks noise; dev EER is still logged to spot a
broken model.
--consistency L (plan B, off by default): every training clip comes as a pair, the clean crop and a
codec copy of it. Loss = mean CE of both + L * squared distance of the codec logits to the clean
logits, which are a fixed target (no gradient). It aims at the measured failure, codecs shifting
bona fide scores towards spoof, and still gives gradient when CE is saturated on 2019 LA.
--batch_size then counts pairs (2 clips each) and --codec_p is ignored.
--dev_split eval monitors on 2019 LA eval (attacks A07-A19) instead of dev.

  python scripts/train.py --init ckpt/nes2netx_itw_vg.pt --la_root data/LA --nes2net ../Nes2Net \
      --codec_p 0.5 --tag codecaug_L24 --grad_ckpt --freeze_cnn
"""
import argparse
import json
import math
import os
import random
import sys
import time

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from voiceguard.audio import SR, repeat_pad  # noqa: E402
from voiceguard.channel import TRAIN_POOL, apply_channel, random_channel  # noqa: E402
from voiceguard.metrics import eer  # noqa: E402
from voiceguard.model import load_detector, save_detector  # noqa: E402
from voiceguard.rawboost import RawBoost  # noqa: E402

WIN = 4 * SR
DEV_CHANNELS = ("none", "nb8k", "g711u", "gsm", "opus12", "mp3_32")
PROTOCOLS = {"train": "ASVspoof2019.LA.cm.train.trn.txt", "dev": "ASVspoof2019.LA.cm.dev.trl.txt",
             "eval": "ASVspoof2019.LA.cm.eval.trl.txt"}


def read_protocol(la_root, split):
    """[(path, label)], label 1 = bona fide. Layout of the official LA.zip."""
    proto = os.path.join(la_root, "ASVspoof2019_LA_cm_protocols", PROTOCOLS[split])
    items = []
    with open(proto) as f:
        for line in f:
            parts = line.split()
            path = os.path.join(la_root, f"ASVspoof2019_LA_{split}", "flac", parts[1] + ".flac")
            items.append((path, int(parts[-1] == "bonafide")))
    return items


def stratified(items, n, seed):
    if not n or n >= len(items):
        return items
    rng = np.random.default_rng(seed)
    idx = [np.flatnonzero([lab == c for _, lab in items]) for c in (0, 1)]
    nb = round(n * len(idx[1]) / len(items))
    keep = np.concatenate([rng.choice(idx[1], nb, replace=False), rng.choice(idx[0], n - nb, replace=False)])
    return [items[i] for i in sorted(keep)]


def fix_length(x, n):
    """Codecs add or drop a few ms; trim or zero-pad back to n samples."""
    return x[:n] if len(x) >= n else np.pad(x, (0, n - len(x)))


class TrainSet(Dataset):
    """Random 4 s crop -> RawBoost -> codec with probability codec_p.
    pairs=True returns the crop and a codec copy of it (2 x WIN) for the consistency loss."""

    def __init__(self, items, rawboost, codec_p, pool, pairs=False, codec_ids=False):
        self.items, self.rawboost, self.codec_p, self.pool = items, rawboost, codec_p, pool
        self.pairs, self.codec_ids = pairs, codec_ids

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
        if self.rawboost is not None:
            wav = self.rawboost(wav)
        if self.pairs:
            coded = random_channel(wav, rng, self.pool)[0]
            return torch.from_numpy(np.stack([fix_length(wav, WIN), fix_length(coded, WIN)])), label
        codec = 0  # 0 = clean, k = pool[k - 1]
        if self.codec_p and rng.random() < self.codec_p:
            wav, name = random_channel(wav, rng, self.pool)
            codec = 1 + self.pool.index(name)
        if self.codec_ids:
            return torch.from_numpy(fix_length(wav, WIN)), label, codec
        return torch.from_numpy(fix_length(wav, WIN)), label


class DevSet(Dataset):
    """First 4 s (tiled if shorter, as in deployment); clip k goes through DEV_CHANNELS[k % 6]."""

    def __init__(self, items, channels=DEV_CHANNELS):
        self.items, self.channels = items, channels

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, label = self.items[i]
        ch = self.channels[i % len(self.channels)]
        wav = apply_channel(repeat_pad(sf.read(path, dtype="float32")[0], WIN), ch)
        return torch.from_numpy(fix_length(wav, WIN)), label, i % len(self.channels)


@torch.no_grad()
def evaluate(model, loader, device, amp_dtype, n_channels):
    model.eval()
    scores, labels, chans = [], [], []
    for x, y, c in loader:
        with torch.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
            out = model(x.to(device))
        scores.append(out[:, 1].float().cpu().numpy())
        labels.append(y.numpy())
        chans.append(c.numpy())
    s, y, c = map(np.concatenate, (scores, labels, chans))
    per = {}
    for k in range(n_channels):
        m = c == k
        if (y[m] == 1).any() and (y[m] == 0).any():
            per[DEV_CHANNELS[k]] = float(eer(s[m & (y == 1)], s[m & (y == 0)])[0])
    return float(eer(s[y == 1], s[y == 0])[0]), per


def consistency_loss(out, y, crit, lam):
    """out: 2B x 2 logits, the B clean clips first and their codec copies second.
    Returns (loss, ce, consistency); the clean logits are detached, so only the codec copy is
    pulled towards the clean score."""
    b = len(y)
    clean, coded = out[:b].float(), out[b:].float()
    ce = (crit(clean, y) + crit(coded, y)) / 2
    cons = ((coded - clean.detach()) ** 2).sum(1).mean()
    return ce + lam * cons, ce.detach(), cons.detach()


class GradReverse(torch.autograd.Function):
    """Identity forward; gradient multiplied by -lam backward."""

    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return -ctx.lam * grad, None


def make_codec_head(dim, n_classes, device, norm="none"):
    """Codec classifier of --grl. Built inside a forked RNG so the global random stream (DataLoader
    shuffling and worker seeds) stays exactly as in the run without --grl."""
    with torch.random.fork_rng(devices=[]):
        layers = [nn.LayerNorm(dim)] if norm == "layernorm" else []
        head = nn.Sequential(*layers, nn.Linear(dim, 1024), nn.ReLU(), nn.Linear(1024, n_classes))
    return head.to(device)


def set_bn_eval(model):
    for m in model.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            m.eval()


RECALIB_BS = 32  # clips per batch of --bn_recalib, the batch size of adabn.py


@torch.no_grad()
def recalibrate_bn(model, dataset, n_batches, device, amp_dtype, seed, num_workers=0, pairs=False):
    """--bn_recalib: reset the classifier's BatchNorm running statistics and re-estimate them as the plain
    average over n_batches random training batches. Weights are untouched, the global torch, NumPy and
    Python random streams are left as they were, and the BatchNorm layers end in eval mode with their
    momentum restored. Returns (BatchNorm layers, clips seen)."""
    bns = [m for m in model.backend.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    momenta = [m.momentum for m in bns]
    np_state, py_state = np.random.get_state(), random.getstate()
    n_clips = 0
    with torch.random.fork_rng(devices=[]):
        loader = DataLoader(dataset, batch_size=RECALIB_BS, shuffle=True, num_workers=num_workers,
                            generator=torch.Generator().manual_seed(seed))
        model.eval()
        for m in bns:
            m.reset_running_stats()
            m.momentum = None  # cumulative average over all batches
            m.train()
        for i, batch in enumerate(loader):
            if i == n_batches:
                break
            x = batch[0].to(device)
            if pairs:  # B x 2 x WIN -> 2B x WIN, as in training
                x = torch.cat([x[:, 0], x[:, 1]])
            with torch.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
                model(x)
            n_clips += len(x)
        del loader
    if not n_clips:
        raise ValueError("--bn_recalib saw no training clip")
    for m, mom in zip(bns, momenta):
        m.momentum = mom
        m.eval()
    np.random.set_state(np_state)
    random.setstate(py_state)
    return len(bns), n_clips


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True, help="VoiceGuard checkpoint to start from")
    ap.add_argument("--la_root", required=True, help="folder with ASVspoof2019_LA_train, _dev, _cm_protocols")
    ap.add_argument("--nes2net", default=os.environ.get("NES2NET", "../Nes2Net"), help="for RawBoost.py")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--codec_p", type=float, default=0.5, help="0 = control run without codec augmentation")
    ap.add_argument("--consistency", type=float, default=0.0,
                    help="plan B: weight of the clean/codec logit consistency term, 0 = off")
    ap.add_argument("--dev_split", choices=["dev", "eval"], default="dev", help="2019 LA split used as dev set")
    ap.add_argument("--pool", nargs="+", default=list(TRAIN_POOL))
    ap.add_argument("--rawboost", type=int, default=1, help="1 = RawBoost algo 8 as upstream, 0 = off")
    ap.add_argument("--num_layers", type=int, default=0, help="encoder truncation, 0 = keep all")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--patience", type=int, default=2)
    ap.add_argument("--select", choices=["dev", "last"], default="dev",
                    help="dev: keep the epoch with the lowest dev EER, stop after --patience epochs without "
                         "improvement; last: train all --epochs and keep the last epoch")
    ap.add_argument("--max_steps", type=int, default=0, help="stop after this many optimiser steps (smoke test)")
    ap.add_argument("--lr", type=float, default=1e-6)
    ap.add_argument("--lr_head", type=float, default=0.0, help="classifier lr, 0 = same as --lr")
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--accum", type=int, default=2, help="gradient accumulation steps")
    ap.add_argument("--amp", choices=["bf16", "fp16", "none"], default="bf16")
    ap.add_argument("--grad_ckpt", action="store_true", help="gradient checkpointing in the encoder")
    ap.add_argument("--freeze_cnn", action="store_true", help="freeze the CNN feature encoder")
    ap.add_argument("--freeze_bn", action="store_true", help="keep classifier BatchNorm statistics fixed")
    ap.add_argument("--bn_recalib", type=int, default=0,
                    help=f"re-estimate classifier BatchNorm statistics on this many training batches of {RECALIB_BS} "
                         "clips before training, 0 = off")
    ap.add_argument("--freeze_encoder", action="store_true", help="freeze the whole SSL encoder, train the classifier only")
    ap.add_argument("--dev_subset", type=int, default=4000)
    ap.add_argument("--train_subset", type=int, default=0, help="for smoke tests only")
    ap.add_argument("--extra_bona", help="file with one bona fide audio path per line, added to 2019 LA train")
    ap.add_argument("--extra_items", help="file with 'path bonafide|spoof' per line, added to 2019 LA train")
    ap.add_argument("--grl", type=float, default=0.0, help="weight A of the codec-classifier loss, 0 = off")
    ap.add_argument("--grl_side", choices=["all", "bona"], default="all", help="clips the codec classifier sees")
    ap.add_argument("--grl_norm", choices=["none", "layernorm"], default="none", help="normalisation at the codec classifier input")
    ap.add_argument("--grl_clip", type=float, default=0.0, help="clip the global gradient norm at this value, 0 = off")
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

    model, info = load_detector(args.init, "cpu", num_layers=args.num_layers or None)
    model.to(args.device)
    if args.freeze_cnn:
        model.ssl.model.freeze_feature_encoder()
    if args.freeze_encoder:
        model.ssl.requires_grad_(False)  # no graph is kept through the encoder, so --grad_ckpt is moot
    elif args.grad_ckpt:
        model.ssl.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    enc = [p for n, p in model.named_parameters() if n.startswith("ssl.") and p.requires_grad]
    head = [p for n, p in model.named_parameters() if n.startswith("backend.")]
    groups = [dict(params=enc, lr=args.lr), dict(params=head, lr=args.lr_head or args.lr)]
    grl = args.grl > 0
    if grl:
        if args.codec_p <= 0 or args.consistency > 0:
            sys.exit("--grl needs --codec_p > 0 and no --consistency")
        codec_head = make_codec_head(model.backend.fc.in_features, len(args.pool) + 1, args.device, args.grl_norm)
        groups.append(dict(params=list(codec_head.parameters()), lr=args.lr_head or args.lr))
        pooled = {}
        model.backend.fc.register_forward_hook(lambda m, inp, out: pooled.__setitem__("x", inp[0]))
        crit_codec = nn.CrossEntropyLoss()
    opt = torch.optim.Adam([g for g in groups if g["params"]], weight_decay=args.weight_decay)
    train_items = stratified(read_protocol(args.la_root, "train"), args.train_subset, args.seed)
    class_weight = [0.1, 0.9]
    extra = []
    if args.extra_bona:
        extra += [(line.strip(), 1) for line in open(args.extra_bona, encoding="utf-8") if line.strip()]
    if args.extra_items:
        for line in open(args.extra_items, encoding="utf-8"):
            parts = line.split()
            if parts:
                if parts[-1] not in ("bonafide", "spoof"):
                    sys.exit(f"--extra_items: label must be bonafide or spoof, got {parts[-1]!r}")
                extra.append((" ".join(parts[:-1]), int(parts[-1] == "bonafide")))
    if extra:
        missing = [p for p, _ in extra if not os.path.exists(p)]
        if missing:
            sys.exit(f"{len(missing)} of {len(extra)} extra training files are missing, e.g. {missing[:3]}")
        train_items = train_items + extra
        n_bona = sum(lab for _, lab in train_items)
        class_weight = [n_bona / len(train_items), 1 - n_bona / len(train_items)]
        print(f"extra training clips: {len(extra)} added ({sum(l for _, l in extra)} bona fide); "
              f"{n_bona} bona fide of {len(train_items)}; CE weights {class_weight}")
    crit = nn.CrossEntropyLoss(weight=torch.tensor(class_weight, device=args.device))
    dev_items = stratified(read_protocol(args.la_root, args.dev_split), args.dev_subset, args.seed)
    rawboost = RawBoost(args.nes2net) if args.rawboost else None
    persistent = args.num_workers > 0
    pairs = args.consistency > 0
    train_set = TrainSet(train_items, rawboost, args.codec_p, tuple(args.pool), pairs, codec_ids=grl)
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, drop_last=True,
                              num_workers=args.num_workers, persistent_workers=persistent, pin_memory=cuda)
    dev_loader = DataLoader(DevSet(dev_items), batch_size=args.batch_size * 2, shuffle=False,
                            num_workers=args.num_workers, persistent_workers=persistent)

    os.makedirs(args.results, exist_ok=True)
    log_path = os.path.join(args.results, f"train_{args.tag}.json")
    best_path = os.path.join(args.out_dir, f"{args.tag}.pt")
    print(f"{args.tag}: {len(train_items)} train / {len(dev_items)} {args.dev_split} clips, encoder layers "
          f"{model.ssl.num_layers}, " + (f"consistency {args.consistency} (pairs)" if pairs else f"codec_p {args.codec_p}")
          + f", pool {args.pool}, device {args.device}")

    recalib = None
    if args.bn_recalib:
        n_bn, n_seen_recalib = recalibrate_bn(model, train_set, args.bn_recalib, args.device, amp_dtype,
                                              args.seed + 1, args.num_workers, pairs)
        recalib = dict(bn_layers=n_bn, clips=n_seen_recalib)
        print(f"BatchNorm statistics of {n_bn} classifier layers re-estimated on {n_seen_recalib} training clips")
    base_eer, base_per = evaluate(model, dev_loader, args.device, amp_dtype, len(DEV_CHANNELS))
    print(f"epoch 0 (initial checkpoint): dev EER {100 * base_eer:.2f}%  {base_per}")
    history = [dict(epoch=0, dev_eer=base_eer, dev_eer_per_channel=base_per)]
    best, bad, step, t_start = base_eer if not args.num_layers else 1.0, 0, 0, time.time()
    selected = None
    if args.select == "dev" and not args.num_layers:
        save_detector(model, best_path, trained=dict(tag=args.tag, epoch=0, dev_eer=base_eer, init=args.init))
        selected = 0

    total_steps = (len(train_loader) // args.accum) * args.epochs
    norm_ref = None  # pooled-feature norm of the first 200-step window (--grl divergence guard)
    if args.max_steps:
        total_steps = min(total_steps, args.max_steps)
    for epoch in range(1, args.epochs + 1):
        model.train()
        if args.freeze_encoder:
            model.ssl.eval()
        if args.freeze_bn:
            set_bn_eval(model)
        t0, run_loss, run_cons, n_seen, n_clips = time.time(), 0.0, 0.0, 0, 0
        run_codec, codec_seen, adv_batches, n_batches = 0.0, 0, 0, 0
        win_norm, win_codec, win_n, win_c, norm_sum, diverged = 0.0, 0.0, 0, 0, 0.0, False
        hits, totals = np.zeros(len(args.pool) + 1), np.zeros(len(args.pool) + 1)
        opt.zero_grad(set_to_none=True)
        for i, batch in enumerate(train_loader):
            x, y = batch[0].to(args.device, non_blocking=True), batch[1].to(args.device)
            if pairs:  # B x 2 x WIN -> 2B x WIN, clean clips first
                x = torch.cat([x[:, 0], x[:, 1]])
            with torch.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
                out = model(x)
            if pairs:
                loss, _, cons = consistency_loss(out, y, crit, args.consistency)
                run_cons += cons.item() * len(y)
            else:
                loss = crit(out.float(), y)
            if grl:
                keep = (y == 1) if args.grl_side == "bona" else torch.ones_like(y, dtype=torch.bool)
                n_batches += 1
                zn = pooled["x"].float().norm(dim=1)
                win_norm += zn.sum().item()
                norm_sum += zn.sum().item()
                win_n += len(zn)
                if keep.any():
                    adv_batches += 1
                    c = batch[2].to(args.device)[keep]
                    p = min(step / max(total_steps, 1), 1.0)
                    lam = 2.0 / (1.0 + math.exp(-10.0 * p)) - 1.0
                    codec_out = codec_head(GradReverse.apply(pooled["x"].float()[keep], lam))
                    codec_loss = crit_codec(codec_out, c)
                    loss = loss + args.grl * codec_loss
                    run_codec += codec_loss.item() * len(c)
                    win_codec += codec_loss.item() * len(c)
                    win_c += len(c)
                    codec_seen += len(c)
                    pred, cc = codec_out.argmax(1).cpu().numpy(), c.cpu().numpy()
                    np.add.at(totals, cc, 1)
                    np.add.at(hits, cc, pred == cc)
            loss = loss / args.accum
            scaler.scale(loss).backward()
            run_loss += loss.item() * args.accum * len(y)
            n_seen += len(y)
            n_clips += len(x)
            if (i + 1) % args.accum == 0:
                if grl and args.grl_clip > 0:
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_([q for g in opt.param_groups for q in g["params"]], args.grl_clip)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                step += 1
                if step % 200 == 0:
                    print(f"  epoch {epoch} step {step}: loss {run_loss / n_seen:.4f}, "
                          + (f"consistency {run_cons / n_seen:.4f}, " if pairs else "")
                          + f"{n_clips / (time.time() - t0):.1f} clips/s", flush=True)
                    if grl:
                        wn, wc = win_norm / max(win_n, 1), win_codec / max(win_c, 1)
                        norm_ref = norm_ref if norm_ref is not None else wn
                        print(f"    grl window: pooled-feature norm {wn:.4g} (first window {norm_ref:.4g}), codec loss {wc:.4g}", flush=True)
                        if not (math.isfinite(wn) and math.isfinite(wc)) or wn > 10 * norm_ref or wc > 100:
                            diverged = True
                        win_norm, win_codec, win_n, win_c = 0.0, 0.0, 0, 0
                if diverged:
                    break
                if args.max_steps and step >= args.max_steps:
                    break
        dev_eer, per = evaluate(model, dev_loader, args.device, amp_dtype, len(DEV_CHANNELS))
        rec = dict(epoch=epoch, steps=step, train_loss=run_loss / max(n_seen, 1), dev_eer=dev_eer,
                   dev_eer_per_channel=per, minutes=round((time.time() - t0) / 60, 1),
                   clips_per_s=round(n_clips / (time.time() - t0), 1))
        if pairs:
            rec["train_consistency"] = run_cons / max(n_seen, 1)
        if grl:
            rec["pooled_norm"] = norm_sum / max(n_seen, 1)
            rec["pooled_norm_first_window"] = norm_ref
            rec["diverged"] = diverged
            rec["train_codec_loss"] = run_codec / max(codec_seen, 1)
            rec["train_codec_acc"] = float(hits.sum() / max(totals.sum(), 1))
            seen = totals > 0
            rec["train_codec_balanced_acc"] = float((hits[seen] / totals[seen]).mean()) if seen.any() else None
            rec["train_codec_acc_coded"] = float(hits[1:].sum() / max(totals[1:].sum(), 1))  # chance 1 / len(pool)
            rec["grl_active_batch_frac"] = adv_batches / max(n_batches, 1)
            rec["grl_lambda_end"] = 2.0 / (1.0 + math.exp(-10.0 * min(step / max(total_steps, 1), 1.0))) - 1.0
            rec["run_loss_includes_codec"] = True
        if cuda:
            rec["peak_gpu_mem_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
        history.append(rec)
        print(f"epoch {epoch}: loss {rec['train_loss']:.4f}, dev EER {100 * dev_eer:.2f}%  {per}", flush=True)
        if args.select == "last":
            selected = epoch  # every epoch overwrites the checkpoint; dev EER is only logged
        elif dev_eer < best:
            best, bad, selected = dev_eer, 0, epoch
        else:
            bad += 1
        if selected == epoch:
            save_detector(model, best_path, trained=dict(tag=args.tag, epoch=epoch, dev_eer=dev_eer,
                                                         init=args.init, args=vars(args)))
        with open(log_path, "w") as f:
            json.dump(dict(tag=args.tag, args=vars(args), init_info=info, class_weight=class_weight,
                           n_train=len(train_items), bn_recalib=recalib, history=history,
                           best_dev_eer=best if args.select == "dev" else None, select=args.select,
                           selected_epoch=selected, best_ckpt=best_path, hours=round((time.time() - t_start) / 3600, 2),
                           gpu=torch.cuda.get_device_name(0) if cuda else None), f, indent=2, default=str)
        if grl and diverged:
            sys.exit(f"GRL diverged in epoch {epoch} (pooled-feature norm or codec loss out of bounds); log in {log_path}")
        if (args.select == "dev" and bad >= args.patience) or (args.max_steps and step >= args.max_steps):
            break
    sel_eer = next((h["dev_eer"] for h in history if h["epoch"] == selected), None)
    print(f"selected epoch {selected} (--select {args.select}), dev EER "
          f"{'-' if sel_eer is None else f'{100 * sel_eer:.2f}%'} -> {best_path}")


if __name__ == "__main__":
    main()
