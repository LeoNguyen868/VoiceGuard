"""Vietnamese test set from SEA-Spoof (Jack-ppkdczgx/SEA-Spoof, gated, non-commercial academic use only).

Downloads the 4 evaluation parquet files at a pinned revision, checks their SHA-256 against the LFS oids,
then writes the Vietnamese rows (10,057 clips, 16 kHz FLAC) to <out>/flac plus
  labels.txt   "<name> bonafide|spoof"   (read by eval_itw.py: --data_dir <out>/flac --labels <out>/labels.txt)
  systems.txt  "<name> <label> <category> <spoof_type> <source_model> <source_dataset>", empty fields as "-"
  stats.json   counts and hours per label / category / spoof_type
Neither the audio nor the label files may be committed or redistributed; keep both outside the repo.
Needs a HF login whose account was granted access (hf auth login).
  python -I scripts/prep_seaspoof_vi.py --raw ../../data/seaspoof/raw --out ../../data/vi_seaspoof
Delete --raw afterwards (it also holds the other six languages).
"""
import argparse
import collections
import hashlib
import io
import json
import os
import re

import pyarrow.parquet as pq
import soundfile as sf
from huggingface_hub import hf_hub_download

REPO, REV = "Jack-ppkdczgx/SEA-Spoof", "132f5dca9b6efe39cf1d3b54a858f167f5a421fc"
FILES = {
    "data/evaluation/evaluation-00000.parquet": "9e8d621303a211d29edce41c60ea80eda2482c928bfee45177ae5f324a08e2ff",
    "data/evaluation/evaluation-00001.parquet": "4fcccba5b35de86312aba017fab3db9fe1b0b952b9bc4416c7cf6a4f82051017",
    "data/evaluation/evaluation-00002.parquet": "08e2e0930112d88c50bda2250122dd36f68c1a969a0e57eae042ce82103e8f60",
    "data/evaluation/evaluation-00003.parquet": "065c682008995ddb87608e709b7c29b193650fe11d6dcfe640b1c6aa780a1197",
}
COLS = ["row_id", "audio", "language", "label", "category", "spoof_type", "source_model", "source_dataset", "sampling_rate"]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def download(raw):
    paths = []
    for f, want in FILES.items():
        p = hf_hub_download(REPO, f, repo_type="dataset", revision=REV, local_dir=raw)
        assert sha256(p) == want, f"SHA-256 mismatch: {f}"
        print(f, "OK", flush=True)
        paths.append(p)
    return paths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True, help="where the parquet files go")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    wav_dir = os.path.join(args.out, "flac")
    os.makedirs(wav_dir, exist_ok=False)
    san = lambda s: re.sub(r"\s+", "_", str(s or "")) or "-"
    rows, seen = [], set()
    count, hours = collections.Counter(), collections.Counter()
    for path in download(args.raw):
        pf = pq.ParquetFile(path)
        for g in range(pf.num_row_groups):
            t = pf.read_row_group(g, columns=COLS)
            idx = [i for i, lang in enumerate(t.column("language").to_pylist()) if lang == "vi"]
            for r in t.take(idx).to_pylist() if idx else []:
                name = "SEAVI_" + re.sub(r"[^A-Za-z0-9_.-]", "_", r["row_id"])
                assert name not in seen, name
                seen.add(name)
                b = r["audio"]["bytes"]
                assert b[:4] == b"fLaC", name
                info = sf.info(io.BytesIO(b))
                assert info.samplerate == 16000 and r["sampling_rate"] == 16000, name
                with open(os.path.join(wav_dir, name + ".flac"), "wb") as f:
                    f.write(b)
                assert r["label"] in ("bonafide", "spoof"), r["label"]
                rows.append([name] + [san(r[k]) for k in ("label", "category", "spoof_type", "source_model", "source_dataset")])
                for k in (r["label"], "cat:" + san(r["category"]), "type:" + san(r["spoof_type"])):
                    count[k] += 1
                    hours[k] += info.duration / 3600
        print(os.path.basename(path), "vi rows so far", len(rows), flush=True)
    with open(os.path.join(args.out, "labels.txt"), "w", encoding="utf-8") as f:
        f.writelines(f"{r[0]} {r[1]}\n" for r in rows)
    with open(os.path.join(args.out, "systems.txt"), "w", encoding="utf-8") as f:
        f.writelines(" ".join(r) + "\n" for r in rows)
    stats = {"total": len(rows), "by": {k: {"n": count[k], "hours": round(hours[k], 2)} for k in sorted(count)}}
    with open(os.path.join(args.out, "stats.json"), "w") as f:
        json.dump(stats, f, indent=1)
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
