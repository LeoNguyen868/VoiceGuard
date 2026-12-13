#!/usr/bin/env bash
# Start VoiceGuard and the AudioSocket bridge for the PBX demo (Asterisk must already run with install.sh's config).
#   VG_API_KEY=<key> VG_ADMIN_PASSWORD=<password> tools/pbx/run_demo.sh
# Uses weights/voiceguard_L14.pt when present; otherwise a tiny random-weight model (scores are meaningless,
# only for checking the call path). Ctrl+C stops both.
set -euo pipefail
cd "$(dirname "$0")/../.."
: "${VG_API_KEY:?set VG_API_KEY}" "${VG_ADMIN_PASSWORD:?set VG_ADMIN_PASSWORD}"
PY="${PY:-python}"
mkdir -p data
echo 0901234567 > data/pbx_registered.txt
export VG_REGISTERED=data/pbx_registered.txt VG_DB="${VG_DB:-data/pbx_demo.db}"
if [ -f weights/voiceguard_L14.pt ]; then
  echo "model: weights/voiceguard_L14.pt"
else
  export VG_RANDOM=tiny
  echo "WARNING: weights/voiceguard_L14.pt not found, using a tiny random-weight model (scores are meaningless)"
fi
"$PY" -m uvicorn voiceguard.api:app --host 0.0.0.0 --port 8000 &
SVC=$!
trap 'kill $SVC $BR 2>/dev/null' EXIT INT TERM
for i in $(seq 1 120); do curl -s -o /dev/null http://127.0.0.1:8000/health && break; sleep 1; done
"$PY" tools/pbx/audiosocket_bridge.py --url http://127.0.0.1:8000 &
BR=$!
echo "dashboard: http://localhost:8000/  (user admin)   dial 1000 from Linphone account khach01"
wait $SVC
