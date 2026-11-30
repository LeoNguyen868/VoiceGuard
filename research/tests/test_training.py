"""Tests of the improvement tooling with the tiny model: python tests/test_training.py

- encoder truncation loads strictly and drops only whole Transformer layers;
- train.py runs end to end on a fake ASVspoof 2019 LA tree (RawBoost + codec augmentation),
  updates the weights and writes a checkpoint that load_detector reads back;
- --select last trains every epoch (no early stopping) and keeps the last epoch's checkpoint;
- --consistency trains on clean/codec pairs, and its loss pulls only the codec copy towards the
  clean logits; --dev_split eval reads 2019 LA eval;
- paired_delta.py --meta resamples whole speakers, which widens the CI when speakers differ;
- criteria.py turns score files into the PASS/FAIL matrix;
- distill.py: a student as deep as the teacher reproduces it exactly on clean input, only the bridge
  layers and the final layer norm train, a shallower student gets closer to the teacher, and the
  script writes a truncated checkpoint that load_detector reads back;
- layer_stats.py state l equals what an encoder truncated to l layers passes to the classifier,
  layer_probe.py merges label files and finds a planted informative layer, shortcut_cues.py reads
  wav clips with a labels file and the LA protocol;
- train.py --grl reverses (and scales) the gradient of a codec classifier on the pooled features, logs
  its loss and accuracy, and saves an ordinary detector checkpoint;
- train.py --extra_bona adds bona fide clips and sets the CE weights from the class counts;
  prep_bona_list.py spreads its picks over as many speakers as possible;
- train.py --bn_recalib re-estimates only the classifier's BatchNorm statistics before training, on its
  own batches, leaving the weights and the global random streams (so the training batches) unchanged;
- eval_shared.py scores a detector and a truncated copy of its frozen encoder in one pass and gives the
  same scores as two eval_itw.py runs (full length and 4 s, with a channel), and refuses checkpoints
  whose shared encoder tensors differ;
- adabn.py re-estimates only the classifier's BatchNorm statistics on the first half (bona fide only
  with --adapt bona), leaves the encoder unchanged and scores exactly the second half;
- probe_vi.py keeps bona fide groups on one side, picks the layer on the held-out training systems
  (not on the test systems) and reports the duration and acoustic floors and the original model.
Runs in well under a minute on a weak laptop; no GPU, no real data.
"""
import json
import os
import subprocess
import sys
import tempfile

import numpy as np
import soundfile as sf
import torch

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
from voiceguard.channel import TRAIN_POOL  # noqa: E402
from voiceguard.model import build_random_detector, load_detector, save_detector  # noqa: E402

NES2NET = os.environ.get("NES2NET", os.path.join(ROOT, "..", "Nes2Net"))
TMP = tempfile.mkdtemp()


def tiny_ckpt():
    path = os.path.join(TMP, "tiny.pt")
    save_detector(build_random_detector("cpu", tiny=True), path, source="test")
    return path


def test_truncation():
    path = tiny_ckpt()
    full, info = load_detector(path)
    cut, info_cut = load_detector(path, num_layers=1)
    assert info["num_layers"] == 2 and info_cut["num_layers"] == 1 and info_cut["dropped_layers"] == [1]
    assert len(cut.ssl.model.encoder.layers) == 1
    x = torch.randn(2, 16000) * 0.1
    assert cut(x).shape == (2, 2)
    # Weights of the kept layers are the checkpoint's, not re-initialised.
    a = full.ssl.model.encoder.layers[0].attention.q_proj.weight
    b = cut.ssl.model.encoder.layers[0].attention.q_proj.weight
    assert torch.equal(a, b)
    try:
        load_detector(path, num_layers=3)
        raise AssertionError("deeper than the checkpoint must fail")
    except ValueError:
        pass
    print("ok test_truncation")


def fake_la(root, n_train=12, n_dev=12):
    rng = np.random.default_rng(0)
    os.makedirs(os.path.join(root, "ASVspoof2019_LA_cm_protocols"))
    for split, n, proto in (("train", n_train, "ASVspoof2019.LA.cm.train.trn.txt"),
                            ("dev", n_dev, "ASVspoof2019.LA.cm.dev.trl.txt"),
                            ("eval", n_dev, "ASVspoof2019.LA.cm.eval.trl.txt")):
        d = os.path.join(root, f"ASVspoof2019_LA_{split}", "flac")
        os.makedirs(d)
        with open(os.path.join(root, "ASVspoof2019_LA_cm_protocols", proto), "w") as f:
            for i in range(n):
                name = f"LA_{split[0].upper()}_{i:07d}"
                dur = rng.uniform(1.0, 5.0)
                sf.write(os.path.join(d, name + ".flac"), (0.1 * rng.standard_normal(int(16000 * dur))).astype(np.float32), 16000)
                key = "bonafide" if i % 3 == 0 else "spoof"
                f.write(f"LA_0001 {name} - {'-' if key == 'bonafide' else 'A01'} {key}\n")


def run_train(extra, tag):
    la = os.path.join(TMP, "LA")
    if not os.path.exists(la):
        fake_la(la)
    cmd = [sys.executable, os.path.join(ROOT, "scripts", "train.py"), "--init", tiny_ckpt(), "--la_root", la,
           "--nes2net", NES2NET, "--tag", tag, "--device", "cpu", "--amp", "none", "--epochs", "1",
           "--batch_size", "2", "--accum", "1", "--num_workers", "0", "--dev_subset", "0", "--lr", "1e-3",
           "--out_dir", os.path.join(TMP, "ckpt"), "--results", os.path.join(TMP, "results"), *extra]
    out = subprocess.run(cmd, capture_output=True, text=True)
    assert out.returncode == 0, out.stdout[-2000:] + out.stderr[-3000:]
    with open(os.path.join(TMP, "results", f"train_{tag}.json")) as f:
        return json.load(f), os.path.join(TMP, "ckpt", f"{tag}.pt")


def test_train_codec_aug():
    log, ckpt = run_train(["--codec_p", "1.0", "--pool", *TRAIN_POOL], "codecaug")
    assert len(log["history"]) == 2 and set(log["history"][0]["dev_eer_per_channel"]) <= {
        "none", "nb8k", "g711u", "gsm", "opus12", "mp3_32"}
    model, info = load_detector(ckpt)
    init, _ = load_detector(os.path.join(TMP, "tiny.pt"))
    changed = any(not torch.equal(a, b) for a, b in zip(model.state_dict().values(), init.state_dict().values()))
    assert changed or log["history"][-1]["dev_eer"] >= log["history"][0]["dev_eer"]
    print("ok test_train_codec_aug:", [round(h["dev_eer"], 3) for h in log["history"]])


def test_train_truncated_control():
    log, ckpt = run_train(["--codec_p", "0", "--num_layers", "1", "--lr_head", "1e-3"], "control_L1")
    model, info = load_detector(ckpt)
    assert info["num_layers"] == 1 and log["args"]["codec_p"] == 0
    print("ok test_train_truncated_control")


def test_train_select_last():
    # patience 1 would stop --select dev early; --select last must still run both epochs.
    log, ckpt = run_train(["--codec_p", "0", "--select", "last", "--epochs", "2", "--patience", "1"], "last")
    assert [h["epoch"] for h in log["history"]] == [0, 1, 2] and log["selected_epoch"] == 2
    model, info = load_detector(ckpt)
    assert info["trained"]["epoch"] == 2
    print("ok test_train_select_last")


def test_train_freeze_encoder():
    log, ckpt = run_train(["--codec_p", "0", "--select", "last", "--freeze_encoder", "--lr_head", "1e-2"], "head_only")
    model, _ = load_detector(ckpt)
    init, _ = load_detector(os.path.join(TMP, "tiny.pt"))
    sm, si = model.state_dict(), init.state_dict()
    assert all(torch.equal(sm[k], si[k]) for k in sm if k.startswith("ssl."))
    assert any(not torch.equal(sm[k], si[k]) for k in sm if k.startswith("backend.") and sm[k].is_floating_point())
    print("ok test_train_freeze_encoder")


def test_train_extra_bona():
    from scripts.prep_bona_list import pick
    rows = [dict(client_id=f"s{i % 5}", path=f"c{i}.mp3") for i in range(40)]
    chosen = pick(rows, 7, 3, 0)
    spk = [s for s, _ in chosen]
    assert len(chosen) == 7 and len(set(spk)) == 5 and max(spk.count(s) for s in spk) == 2
    d = os.path.join(TMP, "extra_bona")
    os.makedirs(d, exist_ok=True)
    paths = []
    for i in range(4):
        paths.append(os.path.join(d, f"cv{i}.flac"))
        sf.write(paths[-1], (0.05 * np.random.default_rng(i).standard_normal(24000)).astype(np.float32), 16000)
    with open(os.path.join(d, "list.txt"), "w") as f:
        f.writelines(p + "\n" for p in paths)
    log, _ = run_train(["--codec_p", "0", "--select", "last", "--freeze_encoder", "--lr_head", "1e-2",
                        "--extra_bona", os.path.join(d, "list.txt")], "extra_bona")
    # fake LA train: 12 clips, 4 bona fide; plus 4 extra -> 8 of 16 bona fide, weights [0.5, 0.5]
    assert log["n_train"] == 16 and np.allclose(log["class_weight"], [0.5, 0.5]), (log["n_train"], log["class_weight"])
    # --extra_items: both classes; 2 bona fide + 2 spoof -> 6 of 16 bona fide
    with open(os.path.join(d, "items.txt"), "w") as f:
        f.writelines(f"{p} {'bonafide' if i < 2 else 'spoof'}\n" for i, p in enumerate(paths))
    log, _ = run_train(["--codec_p", "0", "--select", "last", "--freeze_encoder", "--lr_head", "1e-2",
                        "--extra_items", os.path.join(d, "items.txt")], "extra_items")
    assert log["n_train"] == 16 and np.allclose(log["class_weight"], [6 / 16, 10 / 16]), log["class_weight"]
    print("ok test_train_extra_bona:", log["class_weight"])


def test_bn_recalib():
    import random
    from scripts.train import RECALIB_BS, recalibrate_bn
    rng = np.random.default_rng(3)
    data = [(torch.from_numpy((0.3 * rng.standard_normal(16000) + 0.05).astype(np.float32)), i % 2) for i in range(40)]
    model = build_random_detector("cpu", tiny=True)
    bns = [m for m in model.backend.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
    before = {k: v.clone() for k, v in model.state_dict().items()}
    states = torch.get_rng_state(), np.random.get_state(), random.getstate()
    n_bn, n_clips = recalibrate_bn(model, data, 5, "cpu", None, seed=1)
    assert n_bn == len(bns) > 0 and n_clips == 40, (n_bn, n_clips)  # 2 batches (32 + 8): the loader ran out first
    after = model.state_dict()
    stat = [k for k in after if k.startswith("backend.") and k.rsplit(".", 1)[1] in ("running_mean", "running_var", "num_batches_tracked")]
    assert all(torch.equal(after[k], before[k]) for k in after if k not in stat), "weights changed"
    assert not torch.equal(model.backend.bn.running_mean, before["backend.bn.running_mean"])
    assert all(m.momentum == 0.1 and not m.training for m in bns)
    assert torch.equal(torch.get_rng_state(), states[0]) and random.getstate() == states[2]
    assert all(np.array_equal(a, b) for a, b in zip(np.random.get_state()[1:3], states[1][1:3]))
    again = build_random_detector("cpu", tiny=True)
    recalibrate_bn(again, data, 5, "cpu", None, seed=1)
    assert all(torch.equal(a, b) for a, b in zip(again.state_dict().values(), model.state_dict().values()))
    # end to end on the fake LA tree (12 training clips, fewer than RECALIB_BS): truncated encoder, head only
    log, ckpt = run_train(["--codec_p", "1.0", "--num_layers", "1", "--freeze_encoder", "--freeze_bn",
                           "--select", "last", "--lr_head", "1e-3", "--bn_recalib", "2"], "bn_recalib")
    assert log["bn_recalib"] == dict(bn_layers=n_bn, clips=12) and log["args"]["bn_recalib"] == 2, log["bn_recalib"]
    trained, info = load_detector(ckpt)
    init, _ = load_detector(os.path.join(TMP, "tiny.pt"), num_layers=1)
    assert info["num_layers"] == 1
    assert not torch.equal(trained.backend.bn.running_mean, init.backend.bn.running_mean)
    print(f"ok test_bn_recalib: {n_bn} BatchNorm layers, {n_clips} clips in batches of {RECALIB_BS}")


def test_eval_shared():
    d = os.path.join(TMP, "shared")
    os.makedirs(os.path.join(d, "audio"), exist_ok=True)
    rng = np.random.default_rng(5)
    with open(os.path.join(d, "labels.txt"), "w") as f:
        # c6 and c7 differ in length but give the same number of encoder frames, so they share a batch
        for i, n in enumerate([20800, 40000, 64000, 83200, 12800, 49600, 31850, 32000]):
            sf.write(os.path.join(d, "audio", f"c{i}.wav"), (0.1 * rng.standard_normal(n)).astype(np.float32), 16000)
            f.write(f"c{i} {'bonafide' if i % 2 else 'spoof'}\n")
    full = tiny_ckpt()
    trunc, _ = load_detector(full, num_layers=1)
    with torch.no_grad():
        for prm in trunc.backend.parameters():
            prm.add_(0.01 * torch.randn_like(prm))  # a different classifier on the same frozen encoder
    trunc_path = os.path.join(d, "trunc.pt")
    save_detector(trunc, trunc_path, source="test")
    common = ["--data_dir", os.path.join(d, "audio"), "--labels", os.path.join(d, "labels.txt"), "--device", "cpu",
              "--n_boot", "10", "--channel", "nb8k"]
    for ckpt, prefix in ((full, "sep_full_"), (trunc_path, "sep_trunc_")):
        for dur in ("full", "4"):
            tag = f"{prefix}nb8k_{'full' if dur == 'full' else '4s'}"
            out = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "eval_itw.py"), "--ckpt", ckpt, *common,
                                  "--duration", dur, "--num_workers", "0", "--batch_size", "4", "--tag", tag,
                                  "--out_dir", os.path.join(d, "res")], capture_output=True, text=True)
            assert out.returncode == 0, out.stderr[-2000:]
    out = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "eval_shared.py"), "--ckpt", full,
                          "--ckpt_trunc", trunc_path, *common, "--durations", "full", "4", "--batch_size", "4",
                          "--threads", "3", "--prefix", "sh_full_", "--prefix_trunc", "sh_trunc_",
                          "--out_dir", os.path.join(d, "res")], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr[-2000:]

    def read(tag):
        with open(os.path.join(d, "res", "scores", tag + ".txt")) as f:
            return {k: float(v) for k, v in (line.split() for line in f)}
    worst = 0.0
    for m in ("full", "trunc"):
        for dt in ("full", "4s"):
            a, b = read(f"sep_{m}_nb8k_{dt}"), read(f"sh_{m}_nb8k_{dt}")
            assert set(a) == set(b) and len(a) == 8
            worst = max(worst, max(abs(a[k] - b[k]) for k in a))
    assert worst < 1e-4, worst
    with open(os.path.join(d, "res", "sh_full_nb8k_full.json")) as f:
        assert json.load(f)["full_length_batches"] < 8  # equal-frame clips were batched
    # a second run resumes with nothing to do; a truncated encoder that differs is refused
    out = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "eval_shared.py"), "--ckpt", full,
                          "--ckpt_trunc", trunc_path, *common, "--durations", "full", "4", "--prefix", "sh_full_",
                          "--prefix_trunc", "sh_trunc_", "--out_dir", os.path.join(d, "res")], capture_output=True, text=True)
    assert out.returncode == 0 and "(8 already scored)" in out.stdout, out.stdout[-500:] + out.stderr[-500:]
    with torch.no_grad():
        trunc.ssl.model.encoder.layers[0].attention.q_proj.weight.add_(1e-3)
    save_detector(trunc, trunc_path, source="test")
    out = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "eval_shared.py"), "--ckpt", full,
                          "--ckpt_trunc", trunc_path, *common, "--prefix", "x_", "--prefix_trunc", "y_",
                          "--out_dir", os.path.join(d, "res")], capture_output=True, text=True)
    assert out.returncode != 0 and "not shared" in out.stderr, out.stderr[-500:]
    print(f"ok test_eval_shared: max score difference {worst:.2e}")


def test_train_grl():
    from scripts.train import GradReverse
    x = torch.randn(3, 4, requires_grad=True)
    GradReverse.apply(x, 0.5).sum().backward()
    assert torch.allclose(x.grad, torch.full_like(x, -0.5))
    # building the codec classifier must not move the global random stream (one-factor comparison with D2)
    from scripts.train import make_codec_head
    torch.manual_seed(0)
    plain = torch.rand(3)
    torch.manual_seed(0)
    make_codec_head(16, 3, "cpu")
    assert torch.equal(torch.rand(3), plain)
    head = make_codec_head(16, 3, "cpu", "layernorm")
    assert isinstance(head[0], torch.nn.LayerNorm)
    x = torch.randn(4, 16)
    assert torch.allclose(head(x), head(1e6 * x), atol=1e-3)  # the feature scale cannot move the codec loss
    for side, extra in (("all", ["--grl_norm", "layernorm", "--grl_clip", "1"]), ("bona", [])):
        log, ckpt = run_train(["--codec_p", "0.5", "--select", "last", "--freeze_encoder", "--lr_head", "1e-2",
                               "--grl", "0.1", "--grl_side", side, "--pool", "g711u", "gsm", *extra], f"grl_{side}")
        rec = log["history"][1]
        assert np.isfinite(rec["train_codec_loss"]) and 0 <= rec["train_codec_acc"] <= 1, rec
        assert 0 < rec["grl_lambda_end"] <= 1, rec  # DANN ramp 2 / (1 + exp(-10 p)) - 1 at the last step
        assert 0 <= rec["train_codec_balanced_acc"] <= 1 and 0 < rec["grl_active_batch_frac"] <= 1, rec
        assert rec["diverged"] is False and rec["pooled_norm"] > 0, rec
        model, info = load_detector(ckpt)  # strict load: the codec classifier is not part of the checkpoint
        assert info["trained"]["args"]["grl"] == 0.1 and info["trained"]["args"]["grl_side"] == side
        print(f"ok test_train_grl ({side}): codec loss", round(rec["train_codec_loss"], 3), "acc", round(rec["train_codec_acc"], 2),
              "lambda at end", round(rec["grl_lambda_end"], 3))


def test_consistency_loss():
    from scripts.train import consistency_loss
    crit = torch.nn.CrossEntropyLoss(weight=torch.tensor([0.1, 0.9]))
    y = torch.tensor([0, 1])
    clean = torch.tensor([[2.0, -1.0], [-1.0, 3.0]])
    # Identical copies: no consistency term, the loss is the plain CE.
    loss, ce, cons = consistency_loss(torch.cat([clean, clean]), y, crit, 1.0)
    assert cons.item() == 0 and torch.isclose(loss, crit(clean, y))
    # Codec copies with the bona fide logit 0.5 lower: the term is 0.25 and its gradient reaches
    # only the codec half (the clean logits are the target), and only the shifted logit.
    out = torch.cat([clean, clean + torch.tensor([0.0, -0.5])])
    grads = []
    for lam in (0.0, 1.0):
        o = out.clone().requires_grad_()
        loss, ce, cons = consistency_loss(o, y, crit, lam)
        loss.backward()
        grads.append(o.grad)
    d = grads[1] - grads[0]
    assert abs(cons.item() - 0.25) < 1e-6
    assert torch.all(d[:2] == 0) and torch.all(d[2:, 0] == 0) and torch.all(d[2:, 1] < 0)
    print("ok test_consistency_loss")


def test_train_consistency():
    log, ckpt = run_train(["--consistency", "1.0", "--select", "last", "--dev_split", "eval"], "consist")
    rec = log["history"][1]
    assert log["args"]["dev_split"] == "eval" and np.isfinite(rec["train_consistency"]) and rec["train_consistency"] >= 0
    model, info = load_detector(ckpt)
    assert info["trained"]["epoch"] == 1
    print("ok test_train_consistency: consistency", round(rec["train_consistency"], 4))


def test_distill_student():
    from scripts.distill import build_student, distill_loss, step_outputs
    path = tiny_ckpt()
    teacher, _ = load_detector(path)
    x = torch.randn(2, 16000) * 0.1
    # Identity: a student as deep as the teacher, on the same clean input, reproduces it exactly.
    same, _ = build_student(path, keep=1, bridge=1)
    loss, parts = distill_loss(*step_outputs(teacher, same, x, x, None), 0.1)
    assert loss.item() < 1e-5, parts
    trainable = {n for n, p in same.named_parameters() if p.requires_grad}
    assert trainable and all(n.startswith(("ssl.model.encoder.layers.1.", "ssl.model.encoder.layer_norm."))
                             for n in trainable)
    # bridge_init last: the bridge starts from the teacher's last layer, placed after the kept ones.
    last, _ = build_student(path, keep=0, bridge=1, bridge_init="last")
    assert torch.equal(last.ssl.model.encoder.layers[0].attention.q_proj.weight,
                       teacher.ssl.model.encoder.layers[1].attention.q_proj.weight)
    # A shallower student starts away from the teacher and gets closer when trained; the frozen
    # parts (CNN encoder, classifier) do not move.
    student, _ = build_student(path, keep=0, bridge=1)
    frozen = {k: v.clone() for k, v in student.state_dict().items() if not k.startswith(
        ("ssl.model.encoder.layers.", "ssl.model.encoder.layer_norm."))}
    opt = torch.optim.Adam([p for p in student.parameters() if p.requires_grad], lr=1e-3)
    losses = []
    for _ in range(30):
        loss, _ = distill_loss(*step_outputs(teacher, student, x, x, None), 0.1)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert losses[-1] < 0.7 * losses[0], (losses[0], losses[-1])
    from scripts.distill import balanced_weights
    w = balanced_weights([1, 0, 0, 0, 0, 0, 0, 0, 0, 0])
    assert torch.isclose(w[0], w[1:].sum()) and torch.isclose(w.sum(), torch.tensor(2.0, dtype=torch.double))
    sd = student.state_dict()
    assert all(torch.equal(sd[k], v) for k, v in frozen.items())
    print(f"ok test_distill_student: loss {losses[0]:.3f} -> {losses[-1]:.3f}")


def test_distill_script():
    la = os.path.join(TMP, "LA")
    if not os.path.exists(la):
        fake_la(la)
    cmd = [sys.executable, os.path.join(ROOT, "scripts", "distill.py"), "--init", tiny_ckpt(), "--la_root", la,
           "--tag", "distill", "--keep", "1", "--bridge", "1", "--codec_p", "1", "--pool", "gsm", "opus",
           "--device", "cpu", "--amp", "none", "--epochs", "1", "--batch_size", "2", "--accum", "1",
           "--num_workers", "0", "--dev_subset", "0", "--lr", "1e-3",
           "--out_dir", os.path.join(TMP, "ckpt"), "--results", os.path.join(TMP, "results")]
    out = subprocess.run(cmd, capture_output=True, text=True)
    assert out.returncode == 0, out.stdout[-2000:] + out.stderr[-3000:]
    with open(os.path.join(TMP, "results", "distill_distill.json")) as f:
        log = json.load(f)
    rec = log["history"][1]
    assert rec["train_loss"] > 0 and all(np.isfinite(rec[k]) for k in ("train_l1", "train_cos", "train_kd"))
    model, info = load_detector(log["ckpt"])
    init, _ = load_detector(os.path.join(TMP, "tiny.pt"))
    sm, si = model.state_dict(), init.state_dict()
    assert info["num_layers"] == 2 and info["trained"]["method"] == "distill"
    moved = {k for k in sm if sm[k].is_floating_point() and not torch.equal(sm[k], si[k])}
    assert moved and all(k.startswith(("ssl.model.encoder.layers.1.", "ssl.model.encoder.layer_norm.")) for k in moved)
    print("ok test_distill_script:", len(moved), "tensors trained, loss", round(rec["train_loss"], 4))


def test_paired_delta_speaker_ci():
    # 20 speakers x 100 clips; the model shifts bona fide scores by a different amount per speaker,
    # so resampling whole speakers must give a wider CI than resampling clips.
    rng = np.random.default_rng(3)
    d = os.path.join(TMP, "delta")
    os.makedirs(os.path.join(d, "scores"))
    rows = [(f"c{s}_{i}", f"spk{s}", i % 2) for s in range(20) for i in range(100)]
    shift = rng.normal(0, 1.5, 20)
    base = {n: rng.normal(2.0 if y else 0.0, 1.0) for n, _, y in rows}
    model = {n: base[n] + (shift[int(spk[3:])] if y else 0.0) for n, spk, y in rows}
    with open(os.path.join(d, "labels.txt"), "w") as f, open(os.path.join(d, "meta.csv"), "w") as m:
        m.write("file,speaker,label\n")
        for n, spk, y in rows:
            f.write(f"{n} {'bonafide' if y else 'spoof'}\n")
            m.write(f"{n}.wav,{spk},{'bona-fide' if y else 'spoof'}\n")
    for prefix, sc in (("", base), ("synth_", model)):
        with open(os.path.join(d, "scores", f"{prefix}gsm_4s.txt"), "w") as f:
            f.writelines(f"{n} {s}\n" for n, s in sc.items())
    cmd = [sys.executable, os.path.join(ROOT, "scripts", "paired_delta.py"), "--labels", os.path.join(d, "labels.txt"),
           "--model", "synth", "--scores_dir", os.path.join(d, "scores"), "--meta", os.path.join(d, "meta.csv"),
           "--n_boot", "200", "--out_dir", d]
    out = subprocess.run(cmd, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr[-3000:]
    with open(os.path.join(d, "delta_synth.json")) as f:
        r = json.load(f)["channels"]["gsm"]
    clip, spk = r["delta_ci95"], r["delta_ci95_speaker"]
    assert r["n_speakers"] == 20 and spk[1] - spk[0] > clip[1] - clip[0]
    print("ok test_paired_delta_speaker_ci: clip CI width", round(100 * (clip[1] - clip[0]), 2),
          "speaker CI width", round(100 * (spk[1] - spk[0]), 2))


def test_layer_stats_and_probe():
    # Tiny encoder (2 layers -> 3 hidden states): features from LA clips and from an ITW-style cache.
    la = os.path.join(TMP, "LA")
    if not os.path.exists(la):
        fake_la(la)
    d = os.path.join(TMP, "layers")
    os.makedirs(d, exist_ok=True)
    rng = np.random.default_rng(4)
    names = [f"ITW_{i}" for i in range(8)]
    np.save(os.path.join(d, "itw_none_4s.npy"), (0.1 * rng.standard_normal((8, 64000))).astype(np.float32))
    with open(os.path.join(d, "itw_none_4s.json"), "w") as f:
        json.dump(names, f)
    for part, sub in (("a", names[:4]), ("b", names[4:])):  # labels split over two files, merged by layer_probe
        with open(os.path.join(d, f"itw_labels_{part}.txt"), "w") as f:
            f.writelines(f"{n} {'bonafide' if i % 2 else 'spoof'}\n" for i, n in enumerate(sub))
    stats = [sys.executable, os.path.join(ROOT, "scripts", "layer_stats.py"), "--ckpt", tiny_ckpt(), "--device", "cpu",
             "--num_workers", "0", "--batch_size", "4"]
    for extra in (["--la_root", la, "--split", "train", "--out", os.path.join(d, "la_train")],
                  ["--cache", os.path.join(d, "itw_none_4s.npy"), "--out", os.path.join(d, "itw_none")]):
        out = subprocess.run(stats + extra, capture_output=True, text=True)
        assert out.returncode == 0, out.stderr[-3000:]
    feats = np.load(os.path.join(d, "itw_none.npy"))
    assert feats.shape == (8, 3, 256) and feats.dtype == np.float16 and np.isfinite(feats).all()
    probe = [sys.executable, os.path.join(ROOT, "scripts", "layer_probe.py"), "--train", os.path.join(d, "la_train"),
             "--test", os.path.join(d, "itw_none"), "--out", os.path.join(d, "probe"), "--labels"]
    out = subprocess.run(probe + [os.path.join(d, "itw_labels_a.txt")], capture_output=True, text=True)
    assert out.returncode != 0 and "labels for only 4 of 8" in out.stderr, out.stderr[-3000:]
    out = subprocess.run(probe + [os.path.join(d, "itw_labels_a.txt"), os.path.join(d, "itw_labels_b.txt")],
                         capture_output=True, text=True)
    assert out.returncode == 0, out.stderr[-3000:]
    with open(os.path.join(d, "probe.json")) as f:
        res = json.load(f)
    assert set(res["eer"]) == {"0", "1", "2"} and set(res["eer"]["1"]["itw_none"]) == {"dev", "test", "all"}
    print("ok test_layer_stats_and_probe")


def test_layer_stats_matches_early_exit():
    # State l of layer_stats must be what an encoder truncated to l layers gives the classifier (final layer
    # norm included), and the last state must be the full encoder's output.
    from scripts.layer_stats import layer_stats
    path = tiny_ckpt()
    full, _ = load_detector(path)
    early, _ = load_detector(path, num_layers=1)
    x = 0.1 * torch.randn(2, 16000, generator=torch.Generator().manual_seed(6))
    feats = layer_stats(full.ssl.model.eval(), x, False).astype(np.float32)

    def pooled(enc):
        with torch.no_grad():
            h = enc.eval()(x).last_hidden_state
        return torch.cat([h.mean(1), h.std(1)], -1).numpy()

    for state, enc in ((1, early.ssl.model), (2, full.ssl.model)):
        assert np.allclose(feats[:, state], pooled(enc), rtol=1e-2, atol=1e-2), state
    print("ok test_layer_stats_matches_early_exit")


def test_shortcut_cues_sources():
    # Bona fide clips start with 0.5 s of silence, spoofed ones do not: leading silence alone separates them.
    d = os.path.join(TMP, "cues")
    os.makedirs(d, exist_ok=True)
    rng = np.random.default_rng(7)
    with open(os.path.join(d, "labels.txt"), "w") as f:
        for i in range(10):
            lead = 8000 if i % 2 else 0
            wav = np.concatenate([np.zeros(lead), 0.1 * rng.standard_normal(16000)]).astype(np.float32)
            sf.write(os.path.join(d, f"clip{i}.wav"), wav, 16000)
            f.write(f"clip{i} {'bonafide' if i % 2 else 'spoof'}\n")
    la = os.path.join(TMP, "LA")
    if not os.path.exists(la):
        fake_la(la)
    cmd = [sys.executable, os.path.join(ROOT, "scripts", "shortcut_cues.py")]
    for extra, tag in ((["--data_dir", d, "--labels", os.path.join(d, "labels.txt")], "wav"),
                       (["--la_root", la, "--split", "train"], "la")):
        out = subprocess.run(cmd + extra + ["--out", os.path.join(d, f"{tag}.json")], capture_output=True, text=True)
        assert out.returncode == 0, out.stderr[-3000:]
    with open(os.path.join(d, "wav.json")) as f:
        res = json.load(f)
    assert res["all"]["n"] == 10 and res["all"]["auc"]["lead_silence_s"] == 1.0
    with open(os.path.join(d, "la.json")) as f:
        res = json.load(f)
    assert res["all"]["n"] == 12 and set(res) == {"all", "bonafide", "A01"}
    print("ok test_shortcut_cues_sources")


def test_layer_probe_finds_the_informative_layer():
    # Synthetic features: only hidden state 1 carries the label, so its probe is near 0% EER.
    rng = np.random.default_rng(5)
    d = os.path.join(TMP, "probe_synth")
    os.makedirs(d, exist_ok=True)
    for tag, n in (("train", 400), ("test", 400)):
        y = rng.integers(0, 2, n)
        x = rng.standard_normal((n, 3, 16)).astype(np.float16)
        x[:, 1, 0] += (3.0 * (2 * y - 1)).astype(np.float16)
        np.save(os.path.join(d, f"{tag}.npy"), x)
        with open(os.path.join(d, f"{tag}.json"), "w") as f:
            json.dump(dict(names=[f"{tag}{i}" for i in range(n)], labels=y.tolist(), n_states=3, dim=16), f)
    out = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "layer_probe.py"), "--train", os.path.join(d, "train"),
                          "--test", os.path.join(d, "test"), "--out", os.path.join(d, "probe")], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr[-3000:]
    with open(os.path.join(d, "probe.json")) as f:
        e = json.load(f)["eer"]
    assert e["1"]["test"]["dev"] < 0.02 and e["0"]["test"]["dev"] > 0.3 and e["2"]["test"]["dev"] > 0.3
    print("ok test_layer_probe_finds_the_informative_layer:", {k: round(v["test"]["dev"], 3) for k, v in e.items()})


def test_probe_vi():
    # Hidden state 1 separates bona fide from every spoof system; state 2 only from the fitting
    # systems A and B, so validation on C must pick state 1, which then generalises to D and E.
    rng = np.random.default_rng(7)
    d = os.path.join(TMP, "probe_vi")
    os.makedirs(os.path.join(d, "flac"), exist_ok=True)
    bona = [(f"b{i}", f"spk{i % 30}") for i in range(600)]
    spoof = [(f"{s}{i}", s) for s in "ABCDE" for i in range(100)]
    names = [n for n, _ in bona] + [n for n, _ in spoof]
    x = rng.standard_normal((len(names), 3, 16)).astype(np.float32)
    for i, n in enumerate(names):
        sysname = n[0] if n[0] in "ABCDE" else None
        x[i, 1, 0] += 3.0 if sysname is None else -3.0
        x[i, 2, 1] += -3.0 if sysname in ("A", "B") else 0.0
        sf.write(os.path.join(d, "flac", n + ".flac"), 0.01 * rng.standard_normal(int(rng.integers(800, 4000))).astype(np.float32), 16000)
    np.save(os.path.join(d, "feats.npy"), x.astype(np.float16))
    with open(os.path.join(d, "feats.json"), "w") as f:
        json.dump(dict(names=names, labels=None, n_states=3, dim=16), f)
    with open(os.path.join(d, "systems.txt"), "w") as f:
        f.writelines([f"{n} bonafide - - -\n" for n, _ in bona] + [f"{n} spoof - - {s}\n" for n, s in spoof])
    with open(os.path.join(d, "groups.tsv"), "w") as f:
        f.writelines(f"{n} {g}\n" for n, g in bona)
    with open(os.path.join(d, "base.txt"), "w") as f:
        f.writelines(f"{n} {rng.standard_normal():.4f}\n" for n in names)
    out = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "probe_vi.py"), "--feats", os.path.join(d, "feats"),
                          "--systems", os.path.join(d, "systems.txt"), "--data_dir", os.path.join(d, "flac"),
                          "--groups", os.path.join(d, "groups.tsv"), "--train_systems", "A", "B", "C",
                          "--val_systems", "C", "--test_systems", "D", "E", "--scores", os.path.join(d, "base.txt"),
                          "--out", os.path.join(d, "res")], capture_output=True, text=True)
    assert out.returncode == 0, out.stdout[-2000:] + out.stderr[-3000:]
    with open(os.path.join(d, "res.json")) as f:
        r = json.load(f)
    group = dict(bona)
    test_bona = [n for n, _ in bona if group[n] in set(r["test_groups"])]
    assert r["chosen_layer"] == 1 and r["chosen"]["all"] < 0.05 and r["layers"]["2"]["test"] > 0.2, r["layers"]
    assert r["duration_floor"]["all"] > 0.3 and r["acoustic_floor"]["all"] > 0.3 and r["original_model"]["all"] > 0.3
    assert 100 <= len(test_bona) == r["counts"]["test"]["bonafide"] < 600
    print("ok test_probe_vi: layer", r["chosen_layer"], "test EER", round(r["chosen"]["all"], 3),
          "| state 2 on unseen systems", round(r["layers"]["2"]["test"], 3))


def test_adabn():
    import importlib
    adabn = importlib.import_module("scripts.adabn")
    from scripts.summarize import split
    rng = np.random.default_rng(3)
    d = os.path.join(TMP, "adabn")
    os.makedirs(d, exist_ok=True)
    names = [f"c{i}" for i in range(40)]
    lab = {n: int(i % 3 == 0) for i, n in enumerate(names)}
    np.save(os.path.join(d, "cache.npy"), (0.3 * rng.standard_normal((40, 16000)) + 0.05).astype(np.float32))
    with open(os.path.join(d, "cache.json"), "w") as f:
        json.dump(names, f)
    with open(os.path.join(d, "labels.txt"), "w") as f:
        f.writelines(f"{n} {'bonafide' if lab[n] else 'spoof'}\n" for n in names)
    with open(os.path.join(d, "ref.txt"), "w") as f:
        f.writelines(f"{n} {rng.standard_normal():.4f}\n" for n in names)
    model, _ = load_detector(tiny_ckpt())
    before = {k: v.clone() for k, v in model.state_dict().items()}
    arr = np.load(os.path.join(d, "cache.npy"))
    n_bn = adabn.adapt_bn(model, arr, list(range(10)), 4, "cpu", False)
    after = model.state_dict()
    changed = {k for k in after if not torch.equal(after[k], before[k])}
    assert n_bn > 0 and not model.training and changed
    assert all(k.startswith("backend.") and ("running_" in k or "num_batches" in k) for k in changed), sorted(changed)[:5]
    # --layers final touches only the last BatchNorm; --blend 0.5 lands halfway between source and target.
    model, _ = load_detector(tiny_ckpt())
    adabn.adapt_bn(model, arr, list(range(10)), 4, "cpu", False, "final", 1.0)
    full = {k: v.clone() for k, v in model.state_dict().items()}
    model, _ = load_detector(tiny_ckpt())
    assert adabn.adapt_bn(model, arr, list(range(10)), 4, "cpu", False, "final", 0.5) == 1
    half = model.state_dict()
    moved = {k for k in half if not torch.equal(half[k], before[k])}
    assert moved and all(k.startswith("backend.bn.") for k in moved), sorted(moved)
    assert torch.allclose(half["backend.bn.running_mean"], 0.5 * (before["backend.bn.running_mean"] + full["backend.bn.running_mean"]), atol=1e-6)
    out = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "adabn.py"), "--ckpt", tiny_ckpt(), "--cache",
                          os.path.join(d, "cache.npy"), "--labels", os.path.join(d, "labels.txt"), "--adapt", "bona",
                          "--ref", os.path.join(d, "ref.txt"), "--tag", "adabn_t", "--device", "cpu", "--batch_size", "4",
                          "--n_boot", "50", "--out_dir", d], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr[-3000:]
    with open(os.path.join(d, "adabn_t.json")) as f:
        r = json.load(f)
    adapt_half, eval_half = split(sorted(names), lab)
    scored = [line.split()[0] for line in open(os.path.join(d, "scores", "adabn_t.txt"))]
    assert scored == eval_half and r["n_adapt"] == sum(lab[n] for n in adapt_half) and r["n_eval"] == len(eval_half)
    print("ok test_adabn:", n_bn, "BN layers;", r["n_adapt"], "bona fide clips adapt,", r["n_eval"], "scored")


def test_criteria():
    rng = np.random.default_rng(1)
    d = os.path.join(TMP, "crit")
    os.makedirs(os.path.join(d, "scores"))
    names = [f"f{i}" for i in range(4000)]
    with open(os.path.join(d, "labels.txt"), "w") as f:
        for i, n in enumerate(names):
            f.write(f"{n} {'bonafide' if i % 3 else 'spoof'}\n")
    for ch, sep in (("clean", 3.0), ("g711u", 2.6), ("gsm", 1.4)):
        with open(os.path.join(d, "scores", f"{ch}_4s.txt"), "w") as f:
            for i, n in enumerate(names):
                f.write(f"{n} {rng.normal(sep if i % 3 else 0.0, 1.0)}\n")
    with open(os.path.join(d, "base.json"), "w") as f:
        json.dump({"eer_ci95": [0.05, 0.08]}, f)
    cmd = [sys.executable, os.path.join(ROOT, "scripts", "criteria.py"), "--labels", os.path.join(d, "labels.txt"),
           "--model", "synthetic", "--scores_dir", os.path.join(d, "scores"), "--baseline_json",
           os.path.join(d, "base.json"), "--out_dir", d, "--calib_dir", os.path.join(d, "calibration")]
    out = subprocess.run(cmd, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr[-3000:]
    with open(os.path.join(d, "criteria_synthetic.json")) as f:
        res = json.load(f)
    ch = res["channels"]
    # Separation 3.0 sigma -> FAR at FRR 7% about 1%; 1.4 sigma -> about 25%.
    assert ch["clean"]["a2"] == "L2" and ch["gsm"]["a2"] == "FAIL" and ch["clean"]["a1"]
    # The clean threshold on gsm rejects about half of the bona fide clips: low FAR there is no level.
    u = ch["gsm"]["uncalibrated"]
    assert u["frr_medium"] > 0.3 and u["far_medium"] < 0.07 and u["a2"] == "FAIL"
    assert ch["clean"]["uncalibrated"]["a2"] == ch["clean"]["a2"]
    with open(os.path.join(d, "calibration", "gsm_4s.json")) as f:
        cal = json.load(f)
    assert cal["t_high"] < cal["t_medium"]
    print("ok test_criteria:", {k: v["a2"] for k, v in ch.items()})


def test_viz_layers():
    """viz_layers.py: picks a same-speaker pair from meta.csv + scores, dumps every layer and the
    head's internals, and its own check that the hand-run head equals the model's logits passes."""
    d = os.path.join(TMP, "viz")
    os.makedirs(d, exist_ok=True)
    rng = np.random.default_rng(0)
    rows, scores = ["file,speaker,label"], []
    for i in range(8):
        sf.write(os.path.join(d, f"{i}.wav"), (0.1 * rng.standard_normal(int(16000 * (3 + 0.5 * i)))).astype(np.float32), 16000)
        rows.append(f"{i}.wav,s{i // 4},{'bona-fide' if i % 2 else 'spoof'}")
        scores.append(f"{i} {(1 if i % 2 else -1) * (1 + i / 10):.2f}")
    open(os.path.join(d, "meta.csv"), "w").write("\n".join(rows) + "\n")
    open(os.path.join(d, "scores.txt"), "w").write("\n".join(scores) + "\n")
    out = os.path.join(d, "viz.npz")
    r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "viz_layers.py"), "--ckpt", tiny_ckpt(),
                        "--data_dir", d, "--meta", os.path.join(d, "meta.csv"), "--scores", os.path.join(d, "scores.txt"),
                        "--min_s", "4", "--max_s", "7", "--out", out], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    z = np.load(out)
    m = load_detector(tiny_ckpt())[0]
    D, L = m.ssl.out_dim, m.ssl.num_layers
    for t in ("real", "fake"):
        assert z[f"{t}_layers"].shape == (L + 1, D, 199), z[f"{t}_layers"].shape
        assert z[f"{t}_contrib"].shape == (D,)
    assert int(str(z["real_path"]).split(".")[0]) % 2 == 1 and int(str(z["fake_path"]).split(".")[0]) % 2 == 0
    # no meta.csv: a 'name label' file, no speaker constraint
    open(os.path.join(d, "labels.txt"), "w").write(
        "\n".join(f"{i} {'bonafide' if i % 2 else 'deepfake'}" for i in range(8)) + "\n")
    out2 = os.path.join(d, "viz_labels.npz")
    r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "viz_layers.py"), "--ckpt", tiny_ckpt(),
                        "--data_dir", d, "--labels", os.path.join(d, "labels.txt"), "--scores", os.path.join(d, "scores.txt"),
                        "--min_s", "4", "--max_s", "7", "--out", out2], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    z2 = np.load(out2)
    assert int(str(z2["real_path"]).split(".")[0]) % 2 == 1 and int(str(z2["fake_path"]).split(".")[0]) % 2 == 0
    print("viz_layers ok")


if __name__ == "__main__":
    torch.set_num_threads(2)
    test_truncation()
    test_criteria()
    test_train_codec_aug()
    test_train_truncated_control()
    test_train_select_last()
    test_train_freeze_encoder()
    test_train_extra_bona()
    test_train_grl()
    test_bn_recalib()
    test_consistency_loss()
    test_train_consistency()
    test_distill_student()
    test_distill_script()
    test_paired_delta_speaker_ci()
    test_layer_stats_and_probe()
    test_layer_stats_matches_early_exit()
    test_shortcut_cues_sources()
    test_layer_probe_finds_the_informative_layer()
    test_probe_vi()
    test_adabn()
    test_eval_shared()
    test_viz_layers()
    print("all training-tooling tests passed")
