"""Score clips with the public XLS-R + AASIST checkpoint of Tak et al. (2022), trained on ASVspoof 2019 LA only.

The model is built from model.py of the TakHemlata/SSL_Anti-spoofing repo (--repo, kept outside this
project) and the checkpoint is loaded strictly: a missing or unexpected key stops the run. The score is
column 1 (bona fide) of the output, as in that repo and in this project. Inputs are either the fixed
4 s clips of an eval_itw.py cache (--cache) or a stratified subset of ASVspoof 2019 LA eval (--la_root,
first 4 s tiled if shorter, no channel; the same clips as eval_la19.py), the load check before SEA.

  python scripts/score_aasist.py --repo REPO --ckpt LA_model.pth --xlsr ../Nes2Net/xlsr2_300m.pt \
      --la_root $LA_ROOT --tag la19eval_aasist_none
  python scripts/score_aasist.py --repo REPO --ckpt LA_model.pth --xlsr ../Nes2Net/xlsr2_300m.pt \
      --cache CACHE/flac_none_4s.npy --labels labels.txt --tag seavi_norm_aasist_clean_4s
"""
import argparse
import json
import os
import sys
import time
from types import SimpleNamespace

import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from scripts.eval_itw import read_labels  # noqa: E402
from scripts.eval_la19 import read_eval  # noqa: E402
from scripts.train import WIN, stratified  # noqa: E402
from voiceguard.audio import repeat_pad  # noqa: E402
from voiceguard.metrics import summarize  # noqa: E402


def load_xlsr(xlsr):
    """fairseq's load_model_ensemble_and_task on xlsr2_300m.pt, removing in memory only the config keys
    fairseq 0.12.2 no longer knows (what Nes2Net/patch_fairseq_config.py does by rewriting the file)."""
    import copy
    import re

    import fairseq.checkpoint_utils as cu
    from fairseq.models import MODEL_DATACLASS_REGISTRY
    from fairseq.tasks import TASK_DATACLASS_REGISTRY
    from omegaconf import OmegaConf, _utils
    state = torch.load(xlsr, map_location="cpu", weights_only=False)  # fairseq checkpoint with config objects
    cfg = state["cfg"]
    while True:
        try:
            # what load_checkpoint_to_cpu does after reading the file (its branch for omegaconf < 2.2)
            old, _utils.is_primitive_type = _utils.is_primitive_type, lambda _: True
            try:
                st = {**state, "cfg": OmegaConf.create(copy.deepcopy(cfg))}
            finally:
                _utils.is_primitive_type = old
            OmegaConf.set_struct(st["cfg"], True)
            return cu.load_model_ensemble_and_task([xlsr], state=cu._upgrade_state_dict(st))
        except Exception as e:
            m = re.search(r"Key '([^']+)' not in '(\w+)'", str(e))
            if not m:
                raise
            # the section named by the error: dotted full_key, else the task or model config class
            full = getattr(e, "full_key", "") or ""
            if "." in full:
                section = full.split(".")[0]
            else:
                section = {type_name(TASK_DATACLASS_REGISTRY, cfg["task"]): "task",
                           type_name(MODEL_DATACLASS_REGISTRY, cfg["model"]): "model"}.get(m.group(2))
            if section is None or m.group(1) not in cfg[section]:
                raise
            print(f"removing config key {section}.{m.group(1)} (unknown to {m.group(2)})", file=sys.stderr)
            del cfg[section][m.group(1)]


def type_name(registry, node):
    return registry[node["_name"]].__name__ if node and node.get("_name") in registry else None


def build(repo, ckpt, xlsr, device):
    sys.path.append(os.path.abspath(repo))  # appended: the repo must not shadow installed packages
    import model as aasist  # noqa: E402  (model.py of the repo)
    load = aasist.fairseq.checkpoint_utils.load_model_ensemble_and_task
    loaded = load_xlsr(xlsr)
    aasist.fairseq.checkpoint_utils.load_model_ensemble_and_task = lambda files: loaded
    try:
        net = aasist.Model(SimpleNamespace(), device)  # its SSLModel asks for 'xlsr2_300m.pt'; it gets `loaded`
    finally:
        aasist.fairseq.checkpoint_utils.load_model_ensemble_and_task = load
    del loaded
    sd = torch.load(ckpt, map_location="cpu", weights_only=True)
    sd = {k[len("module."):] if k.startswith("module.") else k: v for k, v in sd.items()}
    net.load_state_dict(sd, strict=True)
    net.to(device).eval()
    return net, len(sd)


@torch.no_grad()
def score(net, clips, batch_size, device, amp):
    out = []
    for i in range(0, len(clips), batch_size):
        x = torch.from_numpy(np.array(clips[i:i + batch_size], dtype=np.float32)).to(device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            out.append(net(x)[:, 1].float().cpu().numpy())
        # extract_feat switches the encoder to train mode if it ever moves it; make sure it never did
        assert not any(m.training for m in net.modules())
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, help="checkout of TakHemlata/SSL_Anti-spoofing")
    ap.add_argument("--ckpt", required=True, help="LA_model.pth")
    ap.add_argument("--xlsr", required=True, help="xlsr2_300m.pt")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--cache", help="eval_itw.py cache .npy (clip names in the .json next to it)")
    src.add_argument("--la_root", help="ASVspoof 2019 LA root: score a stratified subset of eval")
    ap.add_argument("--labels", help="labels file for --cache (EER is reported when given)")
    ap.add_argument("--n", type=int, default=2000, help="LA eval subset size")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out_dir", default="results")
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()

    net, n_keys = build(args.repo, args.ckpt, args.xlsr, args.device)
    amp = args.fp16 and args.device.startswith("cuda")
    t0 = time.time()
    if args.la_root:
        items = stratified(read_eval(args.la_root)[0], args.n, args.seed)
        names = [os.path.splitext(os.path.basename(p))[0] for p, _ in items]
        labels = {n: lab for n, (_, lab) in zip(names, items)}
        clips = [repeat_pad(sf.read(p, dtype="float32")[0], WIN) for p, _ in items]
    else:
        with open(os.path.splitext(args.cache)[0] + ".json") as f:
            names = json.load(f)
        clips = np.load(args.cache, mmap_mode="r")
        labels = read_labels(args.labels) if args.labels else {}
    s = score(net, clips, args.batch_size, args.device, amp)
    os.makedirs(os.path.join(args.out_dir, "scores"), exist_ok=True)
    with open(os.path.join(args.out_dir, "scores", args.tag + ".txt"), "w") as f:
        f.writelines(f"{n} {v}\n" for n, v in zip(names, s))
    res = dict(tag=args.tag, ckpt=os.path.abspath(args.ckpt), n_state_keys=n_keys, strict=True, n=len(names),
               fp16=amp, seconds=round(time.time() - t0, 1))
    if labels:
        y = np.array([labels.get(n, -1) for n in names])
        res.update(summarize(s[y == 1], s[y == 0]))
        print(f"{args.tag}: EER {100 * res['eer']:.2f}% on {res['n_bonafide']} bona fide / {res['n_spoof']} spoof")
    with open(os.path.join(args.out_dir, args.tag + ".json"), "w") as f:
        json.dump(res, f, indent=2, default=str)


if __name__ == "__main__":
    main()
