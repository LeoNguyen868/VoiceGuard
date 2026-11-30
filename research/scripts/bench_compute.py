"""Where does the compute go? Parameters, MACs and latency of frontend vs backend.

Weights do not change parameter counts, MACs or latency, so this runs with random weights
and needs no checkpoint. Latency: median and p90 over --reps runs after --warmup runs.

  python scripts/bench_compute.py --device cpu --threads 4 --durations 1 2 4 8 --out results/bench_cpu.json
  python scripts/bench_compute.py --device cuda --precisions fp32 fp16 --out results/bench_gpu.json
  python scripts/bench_compute.py --device cpu --precisions fp32 int8 ...   (dynamic INT8, CPU only)
  python scripts/bench_compute.py --device cpu --num_layers 12 ...          (truncated encoder)
  python scripts/bench_compute.py --device cuda --precisions fp16 --cuda_graph ...  (graph replay rows)
"""
import argparse
import json
import os
import platform
import sys
import time

import numpy as np
import torch
from torch.utils.flop_counter import FlopCounterMode

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from voiceguard.audio import SR  # noqa: E402
from voiceguard.model import build_random_detector  # noqa: E402


def count_macs(fn, *inputs):
    with FlopCounterMode(display=False) as fc:
        fn(*inputs)
    return fc.get_total_flops() / 2


def timeit(fn, x, device, warmup, reps):
    for _ in range(warmup):
        fn(x)
    times = []
    for _ in range(reps):
        if device == "cuda":
            torch.cuda.synchronize()
        t = time.perf_counter()
        fn(x)
        if device == "cuda":
            torch.cuda.synchronize()
        times.append((time.perf_counter() - t) * 1000)
    return float(np.median(times)), float(np.percentile(times, 90))


def cpu_name():
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=0, help="CPU threads, 0 = torch default")
    ap.add_argument("--durations", type=float, nargs="+", default=[1, 2, 4, 8])
    ap.add_argument("--precisions", nargs="+", default=["fp32"], help="fp32 | fp16 (cuda) | int8 (cpu)")
    ap.add_argument("--batch_sizes", type=int, nargs="+", default=[1, 4],
                    help="throughput sweep on 4 s windows (the service window)")
    ap.add_argument("--hop", type=float, default=2.0, help="service hop in seconds, for calls per device")
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--num_layers", type=int, default=0, help="encoder truncation, 0 = all 24 layers")
    ap.add_argument("--cuda_graph", action="store_true", help="also time CUDA Graph replay of 4 s windows")
    ap.add_argument("--out", default="results/bench.json")
    args = ap.parse_args()
    layers = args.num_layers or None
    if args.threads:
        torch.set_num_threads(args.threads)

    base = build_random_detector("cpu", num_layers=layers)
    res = dict(device=args.device, threads=torch.get_num_threads(), torch=torch.__version__,
               num_layers=base.ssl.num_layers,
               cpu=cpu_name(), gpu=torch.cuda.get_device_name(0) if args.device == "cuda" else None,
               params=dict(frontend=sum(p.numel() for p in base.ssl.parameters()),
                           backend=sum(p.numel() for p in base.backend.parameters())),
               rows=[])

    with torch.no_grad():
        # Some torch builds have no FlopCounterMode formula for the CPU SDPA kernel (the RTX host
        # counted no QK^T / AV matmuls: 1.95 GMACs short at 4 s). The eager attention path has the
        # same MACs and is always counted; latency below still uses the default path.
        cfg = base.ssl.model.config
        attn, cfg._attn_implementation = cfg._attn_implementation, "eager"
        for d in args.durations:  # MACs do not depend on precision
            x = torch.randn(1, int(d * SR)) * 0.1
            feats = base.features(x)
            res["rows"].append(dict(kind="macs", duration_s=d,
                                    frontend_gmacs=count_macs(base.ssl, x) / 1e9,
                                    backend_gmacs=count_macs(base.backend, feats) / 1e9))
        cfg._attn_implementation = attn

        for prec in args.precisions:
            model = build_random_detector("cpu", num_layers=layers)
            if prec == "int8":
                model = torch.ao.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
            model = model.to(args.device).eval()
            amp = prec == "fp16"
            for d in args.durations:
                x = (torch.randn(1, int(d * SR)) * 0.1).to(args.device)
                with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                    feats = model.features(x)
                    e2e = timeit(model, x, args.device, args.warmup, args.reps)
                    fe = timeit(model.features, x, args.device, args.warmup, args.reps)
                    be = timeit(model.backend, feats, args.device, args.warmup, args.reps)
                res["rows"].append(dict(kind="latency", precision=prec, duration_s=d,
                                        e2e_ms_median=e2e[0], e2e_ms_p90=e2e[1],
                                        frontend_ms_median=fe[0], backend_ms_median=be[0],
                                        rtf=e2e[0] / 1000 / d))
                print(f"{prec} {d:>4}s  e2e {e2e[0]:8.1f} ms (p90 {e2e[1]:8.1f})  "
                      f"frontend {fe[0]:8.1f}  backend {be[0]:6.1f}  RTF {e2e[0] / 1000 / d:.3f}")
            # Throughput: each live call needs one 4 s window per hop, so
            # concurrent calls = windows per second * hop.
            for bs in args.batch_sizes:
                x = (torch.randn(bs, 4 * SR) * 0.1).to(args.device)
                with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                    med, p90 = timeit(model, x, args.device, args.warmup, args.reps)
                wps = bs / (med / 1000)
                res["rows"].append(dict(kind="throughput", precision=prec, batch=bs, ms_median=med,
                                        ms_p90=p90, windows_per_s=wps, calls_at_hop=wps * args.hop))
                print(f"{prec} batch {bs:>3}  {med:8.1f} ms  {wps:7.1f} windows/s  "
                      f"~{wps * args.hop:6.1f} concurrent calls at {args.hop:g} s hop")
            if args.cuda_graph and args.device == "cuda" and prec in ("fp32", "fp16"):
                from voiceguard.graphs import GraphRunner
                x = (torch.randn(max(args.batch_sizes), 4 * SR) * 0.1).cuda()
                with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                    ref = model(x).float()
                # Eager reference first, then release its cached blocks before the graph pool is allocated:
                # on an 8 GB GPU both together spilled into shared system memory and slowed every replay.
                torch.cuda.empty_cache()
                runner = GraphRunner(model, "cuda", 4 * SR, batch_sizes=tuple(sorted(set(args.batch_sizes))), fp16=amp)
                diff = float((runner(x) - ref).abs().max())
                for bs in args.batch_sizes:
                    med, p90 = timeit(runner, x[:bs], args.device, args.warmup, args.reps)
                    wps = bs / (med / 1000)
                    res["rows"].append(dict(kind="throughput", graph=True, precision=prec, batch=bs, ms_median=med,
                                            ms_p90=p90, windows_per_s=wps, calls_at_hop=wps * args.hop,
                                            graph_vs_eager_max_abs=diff))
                    print(f"{prec} graph batch {bs:>3}  {med:8.1f} ms  {wps:7.1f} windows/s  "
                          f"(max |graph - eager| {diff:.2e})")
                del runner, ref
            # Free this precision's model and graphs before the next one: on an 8 GB GPU the leftovers
            # pushed the next precision into shared system memory (FP16 batch 4 took 544 ms instead of 35 ms).
            del model, x, feats
            if args.device == "cuda":
                torch.cuda.empty_cache()

    for r in res["rows"]:
        if r["kind"] == "macs":
            share = r["backend_gmacs"] / (r["frontend_gmacs"] + r["backend_gmacs"])
            print(f"MACs {r['duration_s']:>4}s  frontend {r['frontend_gmacs']:7.2f} G  "
                  f"backend {r['backend_gmacs']:6.3f} G  backend share {100 * share:.2f}%")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)
    print(f"params frontend {res['params']['frontend'] / 1e6:.1f} M, backend {res['params']['backend'] / 1e6:.3f} M")


if __name__ == "__main__":
    main()
