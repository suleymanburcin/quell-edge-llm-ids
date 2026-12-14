#!/usr/bin/env bash
# QUELL v5 — device state for the on-device measurements (run as root from a TEXT console, Ctrl+Alt+F3, because stopping
# the desktop closes every desktop terminal):
#   sudo bash scripts/50_v5_jetson_prep.sh            -> MAXN_SUPER, jetson_clocks, state recorded, desktop stopped
#   sudo bash scripts/50_v5_jetson_prep.sh --restore  -> desktop started again (power mode stays MAXN_SUPER)
set -e
B="$(cd "$(dirname "$0")/.." && pwd)"; R="$B/results"; mkdir -p "$R"
if [ "${1:-}" = "--restore" ]; then systemctl start gdm3; echo "desktop started"; exit 0; fi
[ "$(id -u)" = 0 ] || { echo "run with sudo"; exit 1; }
nvpmodel -q | grep -q MAXN_SUPER || nvpmodel -m 2
jetson_clocks
sleep 2
{ echo "date: $(date -Is)"; nvpmodel -q; echo "--- jetson_clocks --show"; jetson_clocks --show; } > "$R/clocks.txt" 2>&1
systemctl stop gdm3
sleep 3
{ echo "--- desktop after stop"; systemctl is-active gdm3 || true; free -m; } >> "$R/clocks.txt" 2>&1
chown -R "${SUDO_USER:-$USER}": "$R"
cat "$R/clocks.txt"
echo "ready: MAXN_SUPER + jetson_clocks, desktop stopped"
