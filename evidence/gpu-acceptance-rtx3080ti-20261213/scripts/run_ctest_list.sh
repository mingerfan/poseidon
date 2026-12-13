#!/usr/bin/env bash
# Run a list of CTest names one by one, each under the VRAM guard.
#   run_ctest_list.sh BUILD_DIR OUT_DIR LIMIT_MiB TEST_NAME...
set -u
B=$1; O=$2; limit=$3; shift 3
G=$(dirname "$(readlink -f "$0")")/run_under_vram_guard.sh
mkdir -p "$O"
: > "$O/summary.txt"
for t in "$@"; do
    case "$t" in *bootstrap_e2e*|*resnet20_s2c_first_inference*) echo "REFUSED (heavy VRAM test): $t" | tee -a "$O/summary.txt"; continue;; esac
    s=$(date +%s)
    "$G" "$limit" "$O/$t.peak_MiB" "$O/$t.log" -- ctest --test-dir "$B" -R "^${t}\$" --output-on-failure --timeout 3600
    rc=$?; e=$(( $(date +%s)-s ))
    verdict=$(grep -E '^[0-9]+% tests passed' "$O/$t.log" | tail -1)
    skipped=$(grep -cE 'Skipped|SKIP|Not Run' "$O/$t.log")
    printf '%-46s exit=%-4s %5ss peak=%-6s MiB %s\n' "$t" "$rc" "$e" "$(cat "$O/$t.peak_MiB")" "${verdict:-}" | tee -a "$O/summary.txt"
done
