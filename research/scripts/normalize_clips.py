"""Level- and silence-normalized copy of a folder of clips, identical processing for every clip (both classes).

Per clip: decode to 16 kHz mono, cut leading and trailing frames (20 ms) whose RMS is more than --trim_db below
the loudest frame, scale to --rms_db dBFS (gain lowered when the peak would pass 0.99), write 16-bit FLAC.
Used for the SEA-Spoof Vietnamese set, where duration, level and edge silence alone separate bonafide from
spoof (progress/03-11, section 7a). Duration cannot be equalized this way; report EER per duration bucket.
  python scripts/normalize_clips.py --src ../../data/vi_seaspoof/flac --dst ../../data/vi_seaspoof_norm/flac
"""
import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from voiceguard.audio import SR, load_audio  # noqa: E402

FRAME = SR // 50


def normalize(wav, trim_db, rms_db):
    n = len(wav) // FRAME
    if n:
        frame_db = 10 * np.log10((wav[:n * FRAME].reshape(n, FRAME) ** 2).mean(1) + 1e-12)
        keep = np.flatnonzero(frame_db > frame_db.max() - trim_db)
        wav = wav[keep[0] * FRAME:(keep[-1] + 1) * FRAME]
    gain = 10 ** (rms_db / 20) / (np.sqrt((wav ** 2).mean()) + 1e-9)
    limited = gain * np.abs(wav).max() > 0.99
    if limited:
        gain = 0.99 / np.abs(wav).max()
    return wav * gain, bool(limited)


def one(job):
    src, dst, trim_db, rms_db = job
    wav, limited = normalize(load_audio(src), trim_db, rms_db)
    sf.write(dst, wav, SR, subtype="PCM_16", format="FLAC")
    return len(wav) / SR, limited


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--trim_db", type=float, default=40.0)
    ap.add_argument("--rms_db", type=float, default=-26.0)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    os.makedirs(args.dst, exist_ok=False)
    files = sorted(f for f in os.listdir(args.src) if f.lower().endswith((".flac", ".wav")))
    jobs = [(os.path.join(args.src, f), os.path.join(args.dst, os.path.splitext(f)[0] + ".flac"), args.trim_db, args.rms_db)
            for f in files]
    with ProcessPoolExecutor(args.workers) as ex:
        res = list(ex.map(one, jobs, chunksize=64))
    dur = np.array([r[0] for r in res])
    info = dict(n=len(files), trim_db=args.trim_db, rms_db=args.rms_db, n_peak_limited=int(sum(r[1] for r in res)),
                hours=round(dur.sum() / 3600, 2), median_s=round(float(np.median(dur)), 2))
    with open(os.path.join(os.path.dirname(os.path.normpath(args.dst)), "normalize.json"), "w") as f:
        json.dump(info, f, indent=1)
    print(info)


if __name__ == "__main__":
    main()
