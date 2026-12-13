#!/usr/bin/env bash
# Run a command in its own process group and kill the whole group if GPU memory
# use exceeds a limit.
#   run_under_vram_guard.sh LIMIT_MiB PEAK_FILE LOG_FILE -- command [args...]
# stdout/stderr of the command go to LOG_FILE; the peak (MiB) goes to PEAK_FILE.
set -u
limit=$1; peakfile=$2; logfile=$3; shift 3
[[ "${1:-}" == -- ]] && shift
others=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)
if [[ "$others" != 0 ]]; then
    echo "VRAM_GUARD: $others other process(es) already use the GPU; not starting" | tee "$logfile"
    echo 0 > "$peakfile"; exit 99
fi
setsid "$@" > "$logfile" 2>&1 &
pid=$!
peak=0; killed=0
while kill -0 "$pid" 2>/dev/null; do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' ')
    if [[ -n "$used" ]]; then
        (( used > peak )) && peak=$used
        if (( used > limit )); then
            echo "VRAM_GUARD: ${used} MiB exceeds the limit of ${limit} MiB; terminating process group $pid" | tee -a "$logfile"
            kill -TERM -- "-$pid" 2>/dev/null; sleep 3; kill -KILL -- "-$pid" 2>/dev/null; killed=1
            break
        fi
    fi
    sleep 0.5
done
wait "$pid" 2>/dev/null; rc=$?
echo "$peak" > "$peakfile"
if (( killed )); then exit 137; fi
exit "$rc"
