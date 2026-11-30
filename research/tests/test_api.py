"""API tests in-process: python tests/test_api.py

Uses the tiny random-weight model (same structure, ~2 M parameters), so it runs in seconds on a
weak laptop. VG_TEST_FULL=1 uses the full 315 M model (run it on the PC only).
"""
import asyncio
import io
import json
import os
import sys
import tempfile

import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
TMP = tempfile.mkdtemp()
os.environ.update(VG_RANDOM="1", VG_DEVICE="cpu", VG_AUDIT_LOG=os.path.join(TMP, "audit.jsonl"))
torch.set_num_threads(2)

import httpx  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from voiceguard import api  # noqa: E402
from voiceguard.audio import SR  # noqa: E402
from voiceguard.detector import Detector  # noqa: E402
from voiceguard.model import build_random_detector  # noqa: E402
from voiceguard.prefilter import normalize  # noqa: E402

TINY = os.environ.get("VG_TEST_FULL") != "1"
REGISTERED, BLACKLISTED = "0912345678", "0987654321"
api._state.update(detector=Detector(build_random_detector("cpu", tiny=TINY)),
                  model_info={"path": None, "random_weights": True}, device="cpu",
                  registered={normalize(REGISTERED)}, blacklist={normalize(BLACKLISTED)})
client = TestClient(api.app)


def wav_bytes(seconds, fmt="WAV"):
    t = np.arange(int(SR * seconds)) / SR
    x = (0.3 * np.sin(2 * np.pi * 200 * t)).astype(np.float32)
    buf = io.BytesIO()
    sf.write(buf, x, SR, format=fmt)
    return buf.getvalue()


def post(data, name="a.wav", **form):
    return client.post("/v1/analyze", files={"file": (name, data)}, data=form)


def run():
    rows = []
    ok_requests = 0

    def check(case, ok, detail, r=None):
        nonlocal ok_requests
        if r is not None and r.status_code == 200:
            ok_requests += 1
        rows.append((case, "đạt" if ok else "KHÔNG ĐẠT", detail))
        print(("ok   " if ok else "FAIL ") + case + ": " + detail)

    h = client.get("/health").json()
    check("GET /health", h["status"] == "ok" and len(h["channels"]) == 10,
          f"thiết bị {h['device']}, {len(h['channels'])} kênh")
    r = post(wav_bytes(9.5), mode="window", channel="none")
    d = r.json()
    base_level = d["risk_level"]
    check("Tệp WAV 9.5 s, window", r.status_code == 200 and d["n_segments"] == 4,
          f"HTTP {r.status_code}, {d['n_segments']} window, mức {d['risk_level']}, "
          f"suy luận {d['timing_ms']['model']:.0f} ms", r)
    r = post(wav_bytes(9.5), mode="window", channel="g711u")
    check("Mô phỏng kênh G.711", r.status_code == 200 and r.json()["channel_simulated"] == "g711u",
          f"HTTP {r.status_code}", r)
    r = post(wav_bytes(6.0, "FLAC"), name="a.flac", mode="full")
    check("Tệp FLAC, toàn bộ tệp", r.status_code == 200 and r.json()["n_segments"] == 1,
          f"HTTP {r.status_code}, {r.json().get('n_segments')} đoạn", r)
    r = post(wav_bytes(0.3))
    check("Âm thanh 0.3 s (quá ngắn)", r.status_code == 422, f"HTTP {r.status_code}", r)
    r = post(np.zeros(SR * 3, dtype=np.int16).tobytes(), name="silence.raw")
    check("Tệp không phải âm thanh", r.status_code == 415, f"HTTP {r.status_code}", r)
    r = post(wav_bytes(3.0), channel="g729")
    check("Kênh không hỗ trợ (G.729)", r.status_code == 422, f"HTTP {r.status_code}", r)
    r = post(wav_bytes(3.0), mode="stream")
    check("Chế độ không hợp lệ", r.status_code == 422, f"HTTP {r.status_code}", r)
    sil = io.BytesIO()
    sf.write(sil, np.zeros(SR * 3, dtype=np.float32), SR, format="WAV")
    r = post(sil.getvalue())
    check("Tệp im lặng", r.status_code == 422, f"HTTP {r.status_code}", r)

    r = post(wav_bytes(9.5), caller_number="+84 987-654-321")
    d = r.json()
    check("Số trong blacklist", r.status_code == 200 and d["risk_level"] == "HIGH"
          and d["screened_by"] == "prefilter" and d["n_segments"] == 0,
          f"HTTP {r.status_code}, mức {d.get('risk_level')}, không chạy mô hình", r)
    r = post(wav_bytes(9.5), caller_number="0900000000")
    d = r.json()
    check("Số chưa biết", r.status_code == 200 and d["caller_category"] == "unknown"
          and d["risk_level"] != "LOW", f"HTTP {r.status_code}, mức {base_level} -> {d['risk_level']}", r)
    r = post(wav_bytes(9.5), caller_number=REGISTERED)
    d = r.json()
    check("Số khách hàng đã đăng ký", r.status_code == 200 and d["caller_category"] == "registered"
          and d["risk_level"] == base_level, f"HTTP {r.status_code}, mức {d['risk_level']} (không đổi)", r)

    # Streaming: 6 s of PCM in 2 s chunks -> windows [0, 4] and [2, 6].
    pcm = (0.3 * np.sin(2 * np.pi * 200 * np.arange(SR * 6) / SR) * 32767).astype("<i2").tobytes()
    cid = client.post("/v1/calls", data={"caller_number": REGISTERED}).json()["call_id"]
    counts = [len(client.post(f"/v1/calls/{cid}/audio", content=pcm[i * 4 * SR:(i + 1) * 4 * SR]).json()["new_windows"])
              for i in range(3)]
    r = client.post(f"/v1/calls/{cid}/end")
    d = r.json()
    check("Cuộc gọi streaming 6 s", r.status_code == 200 and counts == [0, 1, 1] and d["n_segments"] == 2
          and d["risk_level"] in ("LOW", "MEDIUM", "HIGH"),
          f"cửa sổ mới sau mỗi đoạn 2 s: {counts}; kết thúc với {d.get('n_segments')} window", r)
    r = client.post("/v1/calls", data={"caller_number": BLACKLISTED})
    cid = r.json()["call_id"]
    client.post(f"/v1/calls/{cid}/audio", content=pcm)
    r = client.post(f"/v1/calls/{cid}/end")
    d = r.json()
    check("Cuộc gọi streaming từ số blacklist", d["risk_level"] == "HIGH" and d["n_segments"] == 0,
          f"mức {d['risk_level']}, {d['n_segments']} window được chấm", r)

    async def concurrent(n=4):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api.app), base_url="http://t") as c:
            ids = [(await c.post("/v1/calls")).json()["call_id"] for _ in range(n)]
            b0 = dict(api._state["batcher"].stats)
            rs = await asyncio.gather(*[c.post(f"/v1/calls/{i}/audio", content=pcm[:8 * SR]) for i in ids])
            b1 = dict(api._state["batcher"].stats)
            for i in ids:
                await c.post(f"/v1/calls/{i}/end")
            return rs, b1["windows"] - b0["windows"], b1["batches"] - b0["batches"]

    rs, n_win, n_batch = asyncio.run(concurrent())
    ok_requests += len(rs)  # each ended call writes one audit row
    check("Gom batch giữa các cuộc gọi", all(x.status_code == 200 for x in rs) and n_win == 4 and n_batch < 4,
          f"4 cuộc gọi đồng thời: {n_win} window trong {n_batch} batch")

    with open(os.environ["VG_AUDIT_LOG"], encoding="utf-8") as f:
        logs = [json.loads(line) for line in f]
    no_raw = all("audio" not in x and "caller_number" not in x for x in logs)
    check("Audit log", len(logs) == ok_requests and all("file_sha256" in x for x in logs) and no_raw,
          f"{len(logs)} bản ghi cho {ok_requests} yêu cầu hợp lệ, có hash, không có âm thanh và số điện thoại")
    return rows


if __name__ == "__main__":
    rows = run()
    assert all(r[1] == "đạt" for r in rows)
