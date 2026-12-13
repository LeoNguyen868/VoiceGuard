#!/usr/bin/env bash
# Place a call to extension 1000 from the "attacker" account, playing an audio file (for example a
# voice cloned with ElevenLabs) as the caller's voice. The audio goes through SIP/RTP with G.711
# like any other call, and Asterisk forks it to VoiceGuard.
#   tools/pbx/call_fake.sh clone.mp3 [extra seconds]
set -euo pipefail
IN="${1:?usage: call_fake.sh <audio file> [extra seconds]}"
EXTRA="${2:-3}"
BD="$HOME/.baresip-vg"
[ -f "$BD/accounts" ] || { echo "run sudo tools/pbx/install.sh first"; exit 1; }
WAV="$BD/fake.wav"
ffmpeg -loglevel error -y -i "$IN" -ac 1 -ar 8000 -sample_fmt s16 "$WAV"
DUR=$(ffprobe -v error -show_entries format=duration -of csv=p=0 "$WAV")
sed "s|@WAV@|$WAV|" "$BD/config.tpl" > "$BD/config"
SECS=$(python3 -c "import math;print(math.ceil($DUR)+$EXTRA)")
echo "calling 1000 with $(basename "$IN") (${DUR%.*} s of audio), hanging up after $SECS s"
exec baresip -f "$BD" -e "/dial sip:1000@127.0.0.1" -t "$SECS"
