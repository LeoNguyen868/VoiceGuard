#!/usr/bin/env bash
# Install the VoiceGuard demo PBX into a local Asterisk (Ubuntu 24.04, Asterisk 20).
#   sudo apt install -y asterisk baresip
#   sudo tools/pbx/install.sh
# Generates two SIP passwords unless PHONE_PASS / ATTACKER_PASS are set, writes them to
# /etc/asterisk/voiceguard-passwords.txt (root only), and sets up the attacker softphone
# (baresip) for the user who ran sudo.
set -euo pipefail
[ "$(id -u)" = 0 ] || { echo "run with sudo"; exit 1; }
HERE="$(cd "$(dirname "$0")" && pwd)"
ETC=/etc/asterisk
gen() { python3 -c 'import secrets,string;a=string.ascii_letters+string.digits;print("".join(secrets.choice(a) for _ in range(16)))'; }
PHONE_PASS="${PHONE_PASS:-$(gen)}"
ATTACKER_PASS="${ATTACKER_PASS:-$(gen)}"

if grep -Eq '^\s*bind\s*=\s*0\.0\.0\.0(:5060)?\s*$' "$ETC/pjsip.conf" 2>/dev/null; then
  echo "warning: $ETC/pjsip.conf already binds a transport on port 5060; remove it or the demo transport will fail"
fi

if [ "${PHONE_AUTH:-0}" = 1 ]; then PA="auth=khach01-auth"; else PA="; (no password for the demo phone)"; fi
sed -e "s|@PHONE_PASS@|$PHONE_PASS|" -e "s|@ATTACKER_PASS@|$ATTACKER_PASS|" -e "s|@PHONE_AUTH@|$PA|" \
  "$HERE/asterisk/pjsip_voiceguard.conf" > "$ETC/pjsip_voiceguard.conf"
cp "$HERE/asterisk/extensions_voiceguard.conf" "$ETC/extensions_voiceguard.conf"
chown asterisk:asterisk "$ETC/pjsip_voiceguard.conf" "$ETC/extensions_voiceguard.conf"
chmod 640 "$ETC/pjsip_voiceguard.conf"
grep -q '^#include pjsip_voiceguard.conf' "$ETC/pjsip.conf" || echo '#include pjsip_voiceguard.conf' >> "$ETC/pjsip.conf"
grep -q '^#include extensions_voiceguard.conf' "$ETC/extensions.conf" || echo '#include extensions_voiceguard.conf' >> "$ETC/extensions.conf"
mkdir -p /var/spool/asterisk/monitor && chown asterisk:asterisk /var/spool/asterisk/monitor

umask 077
printf 'khach01 (Linphone): %s\nattacker (baresip): %s\n' "$PHONE_PASS" "$ATTACKER_PASS" > "$ETC/voiceguard-passwords.txt"

# attacker softphone for the sudo user
U="${SUDO_USER:-$USER}"; UH="$(getent passwd "$U" | cut -d: -f6)"; BD="$UH/.baresip-vg"
mkdir -p "$BD"
cp "$HERE/baresip/config" "$BD/config.tpl"
echo "<sip:attacker@127.0.0.1;transport=udp>;auth_pass=$ATTACKER_PASS;regint=0;audio_codecs=PCMU" > "$BD/accounts"
: > "$BD/contacts"
chown -R "$U:$U" "$BD"; chmod 600 "$BD/accounts"

systemctl restart asterisk
sleep 3
asterisk -rx "module load app_audiosocket.so" >/dev/null 2>&1 || true
asterisk -rx "module show like audiosocket"
asterisk -rx "pjsip show endpoints" | grep -E 'Endpoint:|Contact:' || true
asterisk -rx "dialplan show voiceguard" | head -8 || true
echo
echo "passwords: sudo cat $ETC/voiceguard-passwords.txt"
echo "Linphone account: username khach01, domain $(hostname -I | awk '{print $1}'), transport UDP"
