"""Bridge between Asterisk and VoiceGuard: each call that reaches extension 1000 becomes a VoiceGuard call.

Asterisk forks the caller's audio over AudioSocket (TCP, 8 kHz signed 16-bit, 20 ms frames, see
https://docs.asterisk.org/Configuration/Channel-Drivers/AudioSocket/). Before that, the dialplan
calls GET /meta?uuid=..&caller=..&endpoint=.. on this bridge so the call opens with its caller ID.
The bridge upsamples to 16 kHz and sends 0.5 s chunks to POST /v1/calls/{id}/audio, as a PBX
connector would; the channel is g711u because the demo PBX only allows G.711 mu-law.

  VG_API_KEY=<key> python tools/pbx/audiosocket_bridge.py --url http://127.0.0.1:8000
"""
import argparse
import os
import queue
import socket
import socketserver
import struct
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import numpy as np
import requests
import soxr

KIND_HANGUP, KIND_UUID, KIND_AUDIO, KIND_ERROR = 0x00, 0x01, 0x10, 0xFF
META, META_LOCK = {}, threading.Lock()
ARGS = None


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


class MetaHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        q = {k: v[0] for k, v in parse_qs(urlparse(self.path).query).items()}
        if q.get("uuid"):
            with META_LOCK:
                META[q["uuid"].lower()] = q
        self.send_response(204)
        self.end_headers()

    def log_message(self, *a):
        pass


class VoiceGuardCall:
    """Sends audio to VoiceGuard from its own thread, so reading the socket never waits for inference."""

    def __init__(self, uuid, meta):
        self.s = requests.Session()
        if ARGS.api_key:
            self.s.headers["Authorization"] = f"Bearer {ARGS.api_key}"
        self.who = f"{meta.get('endpoint', '?')} {meta.get('caller', '')}".strip()
        r = self.s.post(f"{ARGS.url}/v1/calls", data=dict(caller_number=meta.get("caller", ""), channel=ARGS.channel,
                                                          agent="tong-dai", recording_ref=f"voiceguard-{uuid}"))
        r.raise_for_status()
        self.id = r.json()["call_id"]
        log(f"call {self.id[:8]} opened: {self.who}, caller category {r.json().get('caller_category')}, channel {ARGS.channel}")
        self.q, self.done = queue.Queue(), threading.Event()
        threading.Thread(target=self._send, daemon=True).start()

    def _send(self):
        while True:
            chunk = self.q.get()
            if chunk is None:
                break
            try:
                r = self.s.post(f"{ARGS.url}/v1/calls/{self.id}/audio", data=chunk,
                                headers={"Content-Type": "application/octet-stream"}).json()
                for w in r.get("new_windows", []):
                    log(f"call {self.id[:8]} window {w['start']:5.1f}-{w['end']:5.1f} s: score {w['score']:7.3f}, "
                        f"window {w['level']}, call {r.get('risk_level')} (suspicion {r.get('spoof_percent')})")
            except Exception as e:
                log(f"call {self.id[:8]} audio error: {e}")
        try:
            r = self.s.post(f"{ARGS.url}/v1/calls/{self.id}/end").json()
            log(f"call {self.id[:8]} ended: final {r.get('risk_level')}, highest {r.get('max_level')}")
        except Exception as e:
            log(f"call {self.id[:8]} end error: {e}")
        self.done.set()


def read_exact(sock, n):
    buf = b""
    while len(buf) < n:
        part = sock.recv(n - len(buf))
        if not part:
            return None
        buf += part
    return buf


class AudioSocketHandler(socketserver.BaseRequestHandler):
    def handle(self):
        sock, call, resampler, pending = self.request, None, soxr.ResampleStream(8000, 16000, 1, dtype="int16"), []
        chunk_samples = int(ARGS.chunk * 16000)
        try:
            while True:
                head = read_exact(sock, 3)
                if head is None:
                    break
                kind, length = head[0], struct.unpack(">H", head[1:])[0]
                payload = read_exact(sock, length) if length else b""
                if payload is None:
                    break
                if kind == KIND_UUID:
                    uuid = "-".join(payload.hex()[a:b] for a, b in ((0, 8), (8, 12), (12, 16), (16, 20), (20, 32)))
                    meta = {}
                    for _ in range(20):                                      # the dialplan's HTTP call may lag
                        with META_LOCK:
                            meta = META.pop(uuid, None)
                        if meta is not None:
                            break
                        time.sleep(0.05)
                    call = VoiceGuardCall(uuid, meta or {})
                elif kind == KIND_AUDIO and call is not None:
                    pcm = np.frombuffer(payload, dtype="<i2")
                    pending.append(resampler.resample_chunk(pcm))
                    if sum(len(p) for p in pending) >= chunk_samples:
                        call.q.put(np.concatenate(pending).astype("<i2").tobytes())
                        pending = []
                elif kind == KIND_HANGUP:
                    break
                elif kind == KIND_ERROR:
                    log(f"AudioSocket error frame: {payload.hex()}")
        except (ConnectionResetError, OSError) as e:
            log(f"socket closed: {e}")
        finally:
            if call is not None:
                pending.append(resampler.resample_chunk(np.zeros(0, dtype="int16"), last=True))  # flush the resampler
                if sum(len(p) for p in pending):
                    call.q.put(np.concatenate(pending).astype("<i2").tobytes())
                call.q.put(None)
                call.done.wait(timeout=30)


class Server(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True


def main():
    global ARGS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8000", help="VoiceGuard service")
    ap.add_argument("--api_key", default=os.environ.get("VG_API_KEY", ""))
    ap.add_argument("--channel", default="g711u", help="line codec, selects the per-channel thresholds")
    ap.add_argument("--chunk", type=float, default=0.5, help="seconds of audio per request")
    ap.add_argument("--audiosocket", default="127.0.0.1:9092")
    ap.add_argument("--meta", default="127.0.0.1:9093")
    ARGS = ap.parse_args()
    mh, mp = ARGS.meta.rsplit(":", 1)
    threading.Thread(target=ThreadingHTTPServer((mh, int(mp)), MetaHandler).serve_forever, daemon=True).start()
    ah, port = ARGS.audiosocket.rsplit(":", 1)
    log(f"AudioSocket on {ARGS.audiosocket}, caller IDs on {ARGS.meta}, VoiceGuard at {ARGS.url}")
    with Server((ah, int(port)), AudioSocketHandler) as srv:
        srv.serve_forever()


if __name__ == "__main__":
    main()
