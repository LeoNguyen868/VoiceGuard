"""Load test of the streaming call API: how many concurrent calls meet the latency target?

Each simulated call opens a session, then sends 2 s of 16 kHz PCM every 2 s in real time
(the first window is scored after 4 s, then one window per chunk). The latency of a chunk is
the time from sending it to receiving the window score. For every number of calls N the test
reports p50/p95/p99 latency, the share of windows later than the hop (the service falls
behind), and the average batch size the service formed.

In-process by default (the app runs in this process, no network); --url targets a running server.
  VG_CKPT=ckpt/nes2netx_itw_vg.pt VG_DEVICE=cuda VG_FP16=1 VG_CUDA_GRAPH=1 \
      python scripts/load_test.py --calls 25 50 100 150 200 250 300 --tag gpu_fp16_graph_batch
  VG_BATCH=0 ... python scripts/load_test.py ... --tag gpu_fp16_nobatch      (reference: no batching)
"""
import argparse
import asyncio
import json
import os
import platform
import sys
import time

import httpx
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from voiceguard.audio import SR, load_audio  # noqa: E402

HOP = 2.0


def pcm_chunks(wav, seconds, hop=HOP):
    pcm = (np.clip(np.resize(wav, int(seconds * SR)), -1, 1) * 32767).astype("<i2")
    step = int(hop * SR)
    return [pcm[i:i + step].tobytes() for i in range(0, len(pcm), step)]


async def one_call(client, chunks, start_delay, lat):
    await asyncio.sleep(start_delay)
    r = await client.post("/v1/calls", data={"caller_number": ""})
    r.raise_for_status()
    cid = r.json()["call_id"]
    t_next = time.perf_counter()
    for chunk in chunks:
        t_next += HOP  # real time: the chunk is complete HOP seconds after the previous one
        await asyncio.sleep(max(0.0, t_next - time.perf_counter()))
        t0 = time.perf_counter()
        r = await client.post(f"/v1/calls/{cid}/audio", content=chunk,
                              headers={"content-type": "application/octet-stream"})
        r.raise_for_status()
        if r.json()["new_windows"]:
            lat.append(time.perf_counter() - t0)
    (await client.post(f"/v1/calls/{cid}/end")).raise_for_status()


async def run_level(make_client, n_calls, chunks, seed):
    rng = np.random.default_rng(seed)
    lat = []
    async with make_client() as client:
        h0 = (await client.get("/health")).json()["inference"]
        t0 = time.perf_counter()
        await asyncio.gather(*[one_call(client, chunks, rng.uniform(0, HOP), lat) for _ in range(n_calls)])
        wall = time.perf_counter() - t0
        h1 = (await client.get("/health")).json()["inference"]
    lat = np.array(lat) * 1000
    batches = h1["batches"] - h0["batches"]
    windows = h1["windows"] - h0["windows"]
    return dict(calls=n_calls, windows=int(len(lat)), wall_s=round(wall, 1),
                p50_ms=round(float(np.percentile(lat, 50)), 1), p95_ms=round(float(np.percentile(lat, 95)), 1),
                p99_ms=round(float(np.percentile(lat, 99)), 1), max_ms=round(float(lat.max()), 1),
                late_share=round(float(np.mean(lat > HOP * 1000)), 4),
                mean_batch=round(windows / batches, 2) if batches else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calls", type=int, nargs="+", default=[5, 10, 25, 50, 100])
    ap.add_argument("--seconds", type=float, default=20.0, help="length of each simulated call")
    ap.add_argument("--wav", help="audio to stream (looped); default: speech-like noise")
    ap.add_argument("--url", help="running server, e.g. http://127.0.0.1:8000; default: in-process")
    ap.add_argument("--p95_target_ms", type=float, default=1000.0)
    ap.add_argument("--stop_after_fail", action="store_true", help="stop the sweep at the first failing level")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out_dir", default="results")
    args = ap.parse_args()

    if args.wav:
        wav = load_audio(args.wav)
    else:
        rng = np.random.default_rng(0)
        wav = (0.05 * rng.standard_normal(SR * 4) * np.sin(np.linspace(0, 40 * np.pi, SR * 4)) ** 2).astype(np.float32)
    chunks = pcm_chunks(wav, args.seconds)

    if args.url:
        def make_client():
            # 200 kept-alive connections: httpx's default (100, 20 kept alive) queues requests in the client,
            # while one connection per call reset connections on Windows from about 250 calls (WinError 10054).
            # With p95 <= 1 s and N <= 400 calls, fewer than 200 requests are in flight at once.
            return httpx.AsyncClient(base_url=args.url, timeout=120,
                                     limits=httpx.Limits(max_connections=200, max_keepalive_connections=200))
    else:
        from voiceguard import api

        api._get()
        api._lists()

        def make_client():
            return httpx.AsyncClient(transport=httpx.ASGITransport(app=api.app), base_url="http://vg", timeout=120)

    rows = []
    for n in args.calls:
        row = asyncio.run(run_level(make_client, n, chunks, seed=n))
        row["meets_target"] = row["p95_ms"] <= args.p95_target_ms and row["late_share"] == 0
        rows.append(row)
        print(row, flush=True)
        if args.stop_after_fail and not row["meets_target"]:
            break
    ok = [r["calls"] for r in rows if r["meets_target"]]
    env = {k: os.environ.get(k) for k in ("VG_DEVICE", "VG_FP16", "VG_CUDA_GRAPH", "VG_BATCH", "VG_BATCH_MAX",
                                         "VG_BATCH_WAIT_MS", "VG_CKPT", "VG_RANDOM")}
    out = dict(tag=args.tag, env=env, p95_target_ms=args.p95_target_ms, seconds_per_call=args.seconds,
               max_calls_meeting_target=max(ok) if ok else 0, levels=rows,
               host=platform.processor() or platform.machine())
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, f"loadtest_{args.tag}.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"{args.tag}: largest tested N meeting p95 <= {args.p95_target_ms:.0f} ms: {out['max_calls_meeting_target']}")


if __name__ == "__main__":
    main()
