#!/usr/bin/env bash
# Start DeepSeek-V4.1-Flash-1214 on 8x MI60 as a systemd user service (unit deepseek-1214).
#
#   ./start.sh [SLOTS]     SLOTS = conversations served at once, 1-6 (default 6)
#   MAYA_CONFIG=other.json ./start.sh 6
#
# Layout under $BASE (default: this script's directory):
#   rocm/                 TheRock ROCm for gfx906, unpacked (no system install)
#   maya/                 Project Maya checkout with build-hip/maya-ds4 and its .venv
#   models/DeepSeek-V4.1-Flash-1214-GGUF/{UD-Q4_K_XL,Engram-Q6_K,dspark,vision}/
#   slots/                saved conversation states (kept across restarts)
#   bin/vmtouch           or any vmtouch on PATH
set -euo pipefail
umask 077
base=${BASE:-$(cd -- "$(dirname -- "$0")" && pwd -P)}
cd "$base"

# Every MI60 must be capped at or below this before the engine starts (see power/).
max_watts=150
caps_ok() {
    local d c n=0
    for d in /sys/bus/pci/devices/*; do
        [[ $(<"$d/vendor") == 0x1002 && $(<"$d/device") == 0x66a1 ]] || continue
        c=$(cat "$d"/hwmon/hwmon*/power1_cap 2>/dev/null) || return 1
        [[ $c =~ ^[0-9]+$ ]] && ((c > 0 && c <= max_watts * 1000000)) || return 1
        n=$((n + 1))
    done
    ((n > 0))
}
for ((i = 0; i < 48; i++)); do
    caps_ok && break
    ((i)) || echo "Waiting for every MI60 to be capped at ${max_watts} W or less..." >&2
    sleep 5
done
caps_ok || { echo "MI60 power caps are missing or above ${max_watts} W (systemctl status mi60-power-cap)" >&2; exit 1; }

if [[ ${1:-} != --run ]]; then
    slots=${1:-6}
    [[ $slots =~ ^[1-6]$ ]] || { echo "usage: $0 [1-6]" >&2; exit 2; }
    config=${MAYA_CONFIG:-$base/maya/maya-deepseek-1214-hip.json}
    test -s "$config" || { echo "Missing config: $config" >&2; exit 1; }
    # TimeoutStopSec leaves time for the engine to save the open conversations to slots/.
    exec systemd-run --user --collect --unit=deepseek-1214 --service-type=exec \
        -p TimeoutStopSec=180 -p "WorkingDirectory=$base" \
        "$base/start.sh" --run "$slots" "$config"
fi

slots=$2
config=$3
export ROCM_PATH="$base/rocm" HIP_PATH="$base/rocm"
export PATH="$base/maya/.venv/bin:$ROCM_PATH/bin:$ROCM_PATH/lib/llvm/bin:$base/bin:/usr/local/bin:/usr/bin:/bin"
export LD_LIBRARY_PATH="$ROCM_PATH/lib:$ROCM_PATH/lib64:$ROCM_PATH/lib/llvm/lib"
export HF_HOME="$base/cache/hf" TMPDIR="$base/cache" HSA_ENABLE_SDMA=1 HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export ROCBLAS_USE_HIPBLASLT=0 MAYA_UPDATE_CHECK=0 MAYA_NO_OPEN=1 PYTHONUNBUFFERED=1
export MAYA_DS4_SLOT_DIR="$base/slots"
run="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}/deepseek-1214"
mkdir -p "$MAYA_DS4_SLOT_DIR" "$base/cache" "$run"

# Lock the Engram tables, model shards and drafter in the page cache, one vmtouch per file so each lock stays under
# the per-process memlock limit (the largest file is 81 GB; check with: systemctl --user show -p DefaultLimitMEMLOCK).
# Maya reads these same pages, so:
#   - a restart loads in about 2.5 minutes instead of re-reading 463 GB from spinning disks (over an hour),
#   - the experts lent to long prompts (MAYA_DS4_TP_BORROW) come back from RAM, never from the disk.
# The first start after boot reads every file once. The engine needs about 100 GB of RAM on top of the locked files.
models="$base/models/DeepSeek-V4.1-Flash-1214-GGUF"
tables=("$models"/Engram-Q6_K/*.gguf)
shards=("$models"/UD-Q4_K_XL/*.gguf)
[[ ${#tables[@]} == 2 ]] || { echo 'Expected both Q6_K Engram tables' >&2; exit 1; }
[[ ${#shards[@]} == 8 ]] || { echo 'Expected the eight model shards (shard 8 is replaced by Engram-Q6_K)' >&2; exit 1; }
i=0
for f in "${tables[@]}" "${shards[@]}" "$models/dspark/dspark-xs2.bin"; do
    pidfile="$run/lock-$i.pid"
    vmtouch -m 90G -l -d -w -P "$pidfile" "$f"
    pid=$(<"$pidfile")
    size=$(stat -c %s "$f")
    awk -v bytes="$size" '/^VmLck:/ {locked=$2*1024} END {exit !(locked >= bytes)}' "/proc/$pid/status" \
        || { echo "Not locked: $f" >&2; exit 1; }
    echo "Locked $(basename "$f"): $size bytes"
    i=$((i + 1))
done

cd "$base/maya"
exec ./maya.sh --backend hip --config "$config" --host 127.0.0.1 --port 8080 --plain --parallel "$slots"
