"""Stream one audio file to VoiceGuard as a call, the way a PBX connector does, with a chosen caller number and line.

Unlike voiceguard.simulate, which picks callers, lines and clips at random, this plays exactly the given file: the
demo recorder uses it for the concurrent calls of a scripted scene. The file goes through the line's codec with ffmpeg
and is sent as 16 kHz 16-bit PCM in 0.5 s chunks at the speed of speech.

  VG_API_KEY=<key> python tools/pbx/stream_call.py --file clip.flac --caller 0912000111 --channel opus12 --seconds 20
"""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from voiceguard.audio import SR, load_audio  # noqa: E402
from voiceguard.channel import apply_channel  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--file", required=True)
    ap.add_argument("--caller", default="")
    ap.add_argument("--channel", default="g711u")
    ap.add_argument("--seconds", type=float, default=0, help="loop the file to this length (0 = play once)")
    ap.add_argument("--chunk", type=float, default=0.5)
    ap.add_argument("--agent", default="tong-dai")
    args = ap.parse_args()
    s = requests.Session()
    s.headers["Authorization"] = f"Bearer {os.environ['VG_API_KEY']}"
    wav = load_audio(args.file)
    if args.seconds:
        n = int(args.seconds * SR)
        wav = np.tile(wav, int(np.ceil(n / max(len(wav), 1))))[:n]
    wav = apply_channel(wav, args.channel)
    pcm = (np.clip(wav, -1, 1) * 32767).astype("<i2").tobytes()
    call = s.post(f"{args.url}/v1/calls", data=dict(caller_number=args.caller, channel=args.channel, agent=args.agent,
                                                   recording_ref=f"SIM-{int(time.time())}")).json()
    cid, step, t0 = call["call_id"], int(args.chunk * SR) * 2, time.time()
    r = call
    for k, off in enumerate(range(0, len(pcm), step)):
        r = s.post(f"{args.url}/v1/calls/{cid}/audio", data=pcm[off:off + step],
                   headers={"Content-Type": "application/octet-stream"}).json()
        delay = t0 + (k + 1) * args.chunk - time.time()
        if delay > 0:
            time.sleep(delay)
    end = s.post(f"{args.url}/v1/calls/{cid}/end").json()
    print(f"{cid} {args.caller} {args.channel}: final {end.get('risk_level')}, highest {end.get('max_level')}", flush=True)


if __name__ == "__main__":
    main()
