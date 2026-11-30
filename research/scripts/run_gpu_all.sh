#!/usr/bin/env bash
# All experiments of the thesis in one command, for the GPU machine.
# Edit the paths below, then first a smoke test on 100 files, then the full run:
#   SUBSET=100 bash scripts/run_gpu_all.sh 2>&1 | tee results/run_smoke.log
#   bash scripts/run_gpu_all.sh 2>&1 | tee results/run_gpu_all.log
# Each step skips work already done (score files resume), so the full run reuses the smoke-test scores.
# E1 (parity) exits non-zero if the transformers port does not match fairseq; then nothing else runs.
set -euo pipefail
cd "$(dirname "$0")/.."
${PY:-python} -c "import fairseq; from transformers import Wav2Vec2Model; import librosa, soundfile, fastapi" \
  || { echo "environment check failed: see README (pip install -r requirements.txt \"numpy<2\")"; exit 1; }

NES2NET=${NES2NET:-../Nes2Net}                               # repo with fairseq model code
XLSR=${XLSR:-$NES2NET/xlsr2_300m.pt}                          # fairseq XLS-R 300M
ORIG_CKPT=${ORIG_CKPT:-$NES2NET/WavLM_Nes2Net_X_ITW.pt}       # authors' ITW checkpoint
ITW_DIR=${ITW_DIR:-$NES2NET/data/in_the_wild}
ITW_LABELS=${ITW_LABELS:-$NES2NET/data/in_the_wild_labels.txt}
GOLDEN=${GOLDEN:-}                                            # score file of the 5.42% run, if kept
SUBSET=${SUBSET:-0}                                           # 0 = all 31,779 files
VG_CKPT=ckpt/nes2netx_itw_vg.pt
PY=${PY:-python}
NUM_WORKERS=${NUM_WORKERS:-14}                                # data loading (librosa + ffmpeg) is the bottleneck
EVAL="$PY scripts/eval_itw.py --ckpt $VG_CKPT --data_dir $ITW_DIR --labels $ITW_LABELS --num_workers $NUM_WORKERS"
mkdir -p results ckpt

echo "== E0 convert checkpoint (fairseq names -> transformers names)"
[ -f "$VG_CKPT" ] || $PY scripts/convert_checkpoint.py --src "$ORIG_CKPT" --dst "$VG_CKPT"

echo "== E1 parity: original fairseq model vs transformers port"
$PY scripts/verify_parity.py --nes2net_dir "$NES2NET" --xlsr "$XLSR" --orig_ckpt "$ORIG_CKPT" \
    --vg_ckpt "$VG_CKPT" --data_dir "$ITW_DIR" --n 200 ${GOLDEN:+--golden "$GOLDEN"}

echo "== E2 reproduction on clean ITW: full length (paper protocol for ITW) and first 4 s (service window)"
$EVAL --channel none --duration full --subset "$SUBSET" --tag clean_full
$EVAL --channel none --duration 4 --subset "$SUBSET" --tag clean_4s

echo "== E3 enterprise channels (4 s window, the service setting)"
for ch in nb8k g711u gsm amrnb amrwb g722 opus12 mp3_32; do
  $EVAL --channel $ch --duration 4 --subset "$SUBSET" --tag ${ch}_4s
done

echo "== E4 decision delay: how much audio is needed"
for d in 1 2 3 6; do
  $EVAL --channel none --duration $d --subset "$SUBSET" --tag clean_${d}s
done
$EVAL --channel g711u --duration 2 --subset "$SUBSET" --tag g711u_2s

echo "== E5 FP16 (GPU) and dynamic INT8 (CPU) inference: accuracy"
$EVAL --channel none --duration 4 --subset "$SUBSET" --fp16 --tag clean_4s_fp16
# INT8 runs on CPU, so it uses a stratified subset; its FP32 reference uses the same subset
SUB_CPU=${SUB_CPU:-2000}
$EVAL --channel none --duration 4 --subset $SUB_CPU --device cpu --num_workers 4 --tag clean_4s_cpu_fp32_sub$SUB_CPU
$EVAL --channel none --duration 4 --subset $SUB_CPU --device cpu --num_workers 4 --int8 --tag clean_4s_cpu_int8_sub$SUB_CPU

echo "== E6 compute on GPU and on this machine's CPU (latency + batch throughput)"
# GPU latency at batch 1 is launch-bound and needs a longer warm-up per input shape than CPU
$PY scripts/bench_compute.py --device cuda --precisions fp32 fp16 --batch_sizes 1 4 8 16 32 --warmup 20 --reps 50 --out results/bench_gpu.json
$PY scripts/bench_compute.py --device cpu --precisions fp32 int8 --batch_sizes 1 4 --reps 5 --out results/bench_cpu_gpuhost.json

echo "== E7 threshold calibration per channel + summary tables"
$PY scripts/summarize.py --results results --labels "$ITW_LABELS"
[ "$SUBSET" = 0 ] && $PY scripts/duration_breakdown.py --data_dir "$ITW_DIR" --labels "$ITW_LABELS"
echo "done: see results/summary.md and calibration/*.json"
