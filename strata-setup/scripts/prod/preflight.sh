#!/usr/bin/env bash
# Preflight for a native (systemd) Strata deployment on the dual-B580 host.
# Must run on the HOST (flatpak-spawn --host ...), not inside the toolbox.
# Emits a JSON report on stdout; exits non-zero on a hard failure.
set -euo pipefail
PROD_DIR="$(cd "$(dirname "$0")" && pwd)"
# shellcheck source=env.sh
source "$PROD_DIR/env.sh"

fail=0
json_escape() { printf '%s' "$1" | sed 's/\\/\\\\/g; s/"/\\"/g'; }

# --- GPUs -------------------------------------------------------------------
gpu_count=0
gpu_json=""
for d in /sys/bus/pci/devices/*; do
  [ -r "$d/vendor" ] || continue
  [ "$(cat "$d/vendor")" = "0x8086" ] || continue
  [ "$(cat "$d/class")" = "0x030000" ] || continue
  dev=$(basename "$d")
  gpu_count=$((gpu_count + 1))
  # The CPU-facing link is the root port above the card. The endpoint's own link
  # reads x1 while the card is idle and says nothing about host bandwidth
  # (dev0 is x8 @ PCIe 4.0 and dev1 x4 on this rig).
  host_dev=$(readlink -f "$d" | grep -oE '[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]' | head -1)
  host_base="/sys/bus/pci/devices/$host_dev"
  host_width=$(cat "$host_base/current_link_width" 2>/dev/null || echo unknown)
  host_max_width=$(cat "$host_base/max_link_width" 2>/dev/null || echo unknown)
  host_speed=$(cat "$host_base/current_link_speed" 2>/dev/null || echo unknown)
  gpu_json="$gpu_json{\"slot\":\"$dev\",\"host_port\":\"$host_dev\",\"host_width\":\"$host_width\",\"host_max_width\":\"$host_max_width\",\"host_speed\":\"$host_speed\"},"
done
gpu_json="[${gpu_json%,}]"
[ "$gpu_count" -ge 2 ] || { echo "FAIL: expected 2 Intel GPUs, found $gpu_count" >&2; fail=1; }

render_nodes=$(ls /dev/dri/renderD* 2>/dev/null | wc -l)
[ "$render_nodes" -ge 2 ] || { echo "FAIL: need 2 render nodes, found $render_nodes" >&2; fail=1; }

# --- TDR --------------------------------------------------------------------
tdr=""
for f in /sys/class/drm/card*/device/tile*/gt*/engines/*/job_timeout_ms; do
  [ -r "$f" ] && tdr="$tdr$(cat "$f"),"
done
tdr="[${tdr%,}]"

# --- engine + model ---------------------------------------------------------
[ -x "$ENGINE_BIN" ] || { echo "FAIL: engine binary missing: $ENGINE_BIN" >&2; fail=1; }
MODEL_DIR="${MODEL_DIR:-/home/fra/data/models/gguf/Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-GGUF}"
PACK_DIR="${PACK_DIR:-$REPO_ROOT/Strata-data/packs/swift-iq3_xxs}"
MTP_DIR="${MTP_DIR:-$REPO_ROOT/Strata-data/mtp/rt}"
for p in "$MODEL_DIR" "$PACK_DIR" "$MTP_DIR"; do
  [ -d "$p" ] || { echo "FAIL: missing path: $p" >&2; fail=1; }
done
model_gguf=$(ls "$MODEL_DIR"/Swift-Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-*.gguf 2>/dev/null | head -1 || true)
[ -n "$model_gguf" ] || { echo "FAIL: no IQ3_XXS GGUF in $MODEL_DIR" >&2; fail=1; }

python_bin=$(command -v python3.15 || command -v python3 || true)
[ -n "$python_bin" ] || { echo "FAIL: python3 not found" >&2; fail=1; }

mem_gib=$(awk '/MemTotal/ {printf "%.1f", $2/1048576}' /proc/meminfo)

cat <<JSON
{
  "host": "$(hostname)",
  "kernel": "$(uname -r)",
  "engine": "$(json_escape "$ENGINE_BIN")",
  "python": "$(json_escape "$python_bin")",
  "gpus": $gpu_json,
  "render_nodes": $render_nodes,
  "tdr_job_timeout_ms": $tdr,
  "model_dir": "$(json_escape "$MODEL_DIR")",
  "model_gguf": "$(json_escape "$model_gguf")",
  "pack_dir": "$(json_escape "$PACK_DIR")",
  "mtp_dir": "$(json_escape "$MTP_DIR")",
  "mem_total_gib": $mem_gib,
  "ok": $([ "$fail" -eq 0 ] && echo true || echo false)
}
JSON
exit "$fail"