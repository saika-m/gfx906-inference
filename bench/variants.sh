#!/usr/bin/env bash
# The runs behind bench/results.jsonl, in the order they were made. Each restarts the engine on a copy of a config
# with the given changes (about 2 minutes with the model files locked in RAM) and benchmarks it.
set -u
cd "$(dirname "$0")"
BASE=${BASE:-/opt/gfx906}
run() { echo "=== $1 $(date +%T)"; python -u variant.py "$@" || echo "FAIL $1"; }

# --- Part 1: UD-Q4_K_XL (about a third of the experts in RAM), stock Maya v1.2.23 ---------------------------------
# These ran against the Q4 config before its tuned settings were added; the config in deploy/ now has them.
Q4=(--config "$BASE/maya/maya-deepseek-1214-ud-q4_k_xl-hip.json")
run baseline "${Q4[@]}"
run dspark "${Q4[@]}" MAYA_DS4_DSPARK_CUM=0.35 DS4_DSPARK_SAMPLE=1 --arg --dspark-conf 0.35
run draftmax3 "${Q4[@]}" MAYA_DS4_DRAFT_MAX=3
run split "${Q4[@]}" DS4_SPLIT=10,20,10@0
run sdot4 "${Q4[@]}" DS4_INDEX_SDOT4=1
run ardma "${Q4[@]}" MAYA_DS4_FLOW_AR_DMA=1 DS4_AR_HOST=4
run chunk8k "${Q4[@]}" MAYA_DS4_TP_BORROW=1 --arg --prefill-chunk 8192
run eng32 "${Q4[@]}" DS4_ENGRAM_THREADS=32

P=(DS4_INDEX_SDOT4=1 MAYA_DS4_TP_BORROW=1)
D=(MAYA_DS4_DSPARK_CUM=0.35 DS4_DSPARK_SAMPLE=1 --arg --dspark-conf 0.35)
run combo8k "${Q4[@]}" "${P[@]}" DS4_LENT_RAM_GB=14 --arg --prefill-chunk 8192 --repeat 3
run combo16k "${Q4[@]}" "${P[@]}" DS4_LENT_RAM_GB=28 --arg --prefill-chunk 16384 --repeat 3
run combo8k-dspark "${Q4[@]}" "${P[@]}" DS4_LENT_RAM_GB=14 --arg --prefill-chunk 8192 "${D[@]}" --repeat 3
run baseline2 "${Q4[@]}" --repeat 3

F=("${P[@]}" --arg --prefill-chunk 16384 "${D[@]}")
run final "${Q4[@]}" "${F[@]}" --repeat 3
run final-128k "${Q4[@]}" "${F[@]}" --no-restart --tests deep --depth 131072
run baseline-128k "${Q4[@]}" --tests deep --depth 131072

# Answers streaming while a 32K prompt is read. These ran after the final settings went into the Q4 config, so the
# 8K and baseline runs remove settings instead of adding them.
run final-mix "${Q4[@]}" --no-restart --tests mix --depth 32768 --mix 3
run chunk8-mix "${Q4[@]}" --arg --prefill-chunk 8192 --tests mix --depth 32768 --mix 3
run base-mix "${Q4[@]}" DS4_INDEX_SDOT4=- DS4_DSPARK_SAMPLE=- MAYA_DS4_DSPARK_CUM=- MAYA_DS4_TP_BORROW=- \
    --arg --prefill-chunk - --arg --dspark-conf - --tests mix --depth 32768 --mix 3

# --- Part 2: the gfx906 fusion builds and Maya-M (every expert in VRAM) -------------------------------------------
# From here every run starts with greedy answers that must be right (--tests check,...) before its speed counts.
# The Maya-M runs before mm-nb* used the Maya-M config as it was first written: the Q4 config's settings, the
# Maya-M pack. The config in deploy/ is the end result (mm-nb4).
T=(--tests check,code,prose,deep,team --repeat 3)
STOCK=$BASE/maya/build-hip/maya-ds4.stock          # v1.2.23 as released
FUSE=$BASE/maya/build-hip/maya-ds4                 # v1.2.23 + mixa3607's 001-gfx906-fusion.patch
ILP=$BASE/maya/build-hip-ilp/maya-ds4              # the same, compiled with -mllvm -amdgpu-sched-strategy=max-ilp
MM=(--config "$PWD/maya-m-first.json")             # the Q4 config with the Maya-M pack, tokenizer and log

run now "${Q4[@]}" --exe "$STOCK" --no-restart "${T[@]}"
run fuse "${Q4[@]}" --exe "$FUSE" "${T[@]}"
run fuse-rf2 "${Q4[@]}" --exe "$FUSE" DS4_ROUTE_FUSE=2 "${T[@]}"
run fuse-rf1 "${Q4[@]}" --exe "$FUSE" DS4_ROUTE_FUSE=1 "${T[@]}"
run ilp "${Q4[@]}" --exe "$ILP" "${T[@]}"
run mm "${MM[@]}" --exe "$STOCK" "${T[@]}"
run mm-fuse "${MM[@]}" --exe "$FUSE" "${T[@]}"
run mm-fuse-rf2 "${MM[@]}" --exe "$FUSE" DS4_ROUTE_FUSE=2 "${T[@]}"

# Layer splits that keep every expert in VRAM (the automatic split left ~20 GB of the second group's experts in RAM).
run mm-s10 "${MM[@]}" --exe "$FUSE" DS4_SPLIT=10,21,9@0 "${T[@]}"
run mm-s19 "${MM[@]}" --exe "$FUSE" DS4_SPLIT=19,21 "${T[@]}"
# Host time per batched step, then eight one-GPU groups with pipelined decode instead of two tensor-parallel groups.
run mm-s10-ht "${MM[@]}" --exe "$FUSE" DS4_SPLIT=10,21,9@0 MAYA_DS4_TRUNK_HOST_TIMING=1 --tests team
run mm-tp1-pipe "${MM[@]}" --exe "$FUSE" --arg --tp 1 MAYA_DS4_PIPE=1 MAYA_DS4_TRUNK_HOST_TIMING=1 "${T[@]}"
# The drafter's blocks on member 1 so the lead keeps every trunk expert; then host-free tensor-parallel layers.
S=("${MM[@]}" --exe "$FUSE" DS4_SPLIT=10,21,9@0 MAYA_DS4_TRUNK_HOST_TIMING=1)
run mm-dd1 "${S[@]}" MAYA_DS4_DRAFT_DEV=1 "${T[@]}"
run mm-dd1-hf "${S[@]}" MAYA_DS4_DRAFT_DEV=1 MAYA_DS4_HOST_FREE_TP=1 "${T[@]}"
# No borrowing: nothing to copy back after a long prompt; then smaller prompt chunks.
S=("${MM[@]}" --exe "$FUSE" DS4_SPLIT=10,21,9@0 MAYA_DS4_DRAFT_DEV=1 MAYA_DS4_TP_BORROW=-)
run mm-nb "${S[@]}" "${T[@]}"
run mm-nb8 "${S[@]}" --arg --prefill-chunk 8192 "${T[@]}"
run mm-nb4 "${S[@]}" --arg --prefill-chunk 4096 "${T[@]}"
run mm-nb4-128k "${S[@]}" --arg --prefill-chunk 4096 --no-restart --tests deep --depth 131072
run mm-nb4-mix "${S[@]}" --arg --prefill-chunk 4096 --no-restart --tests mix --depth 32768 --mix 3
run mm-nb8-128k "${S[@]}" --arg --prefill-chunk 8192 --tests deep --depth 131072
run mm-nb8-mix "${S[@]}" --arg --prefill-chunk 8192 --no-restart --tests mix --depth 32768 --mix 3

# --- Part 3: deploy/maya-deepseek-1214-maya-m-hip.json as it runs ---------------------------------------------------
systemctl --user stop deepseek-1214.service && "$BASE/start.sh" 6
run prod --no-restart "${T[@]}"
run prod-team6 --no-restart --tests team --team 6
# prod-128k, prod-256k and prod-mix ran beside an outside request (a long thinking answer); the -b runs, c4-128k-*
# and seq-* below repeat them on an idle engine.
run prod-128k --no-restart --tests deep --depth 131072
run prod-256k --no-restart --tests deep --depth 262144
run prod-mix --no-restart --tests mix --depth 32768 --mix 3
# Decode at 129K by prompt chunk size, two reads each.
d=(--tests deep --depth 131072)
run c4-128k-a "${d[@]}"
run c4-128k-b --no-restart "${d[@]}"
run c8-128k-a --arg --prefill-chunk 8192 "${d[@]}"
run c8-128k-b --no-restart --arg --prefill-chunk 8192 "${d[@]}"
run c16b-128k-a --arg --prefill-chunk 16384 MAYA_DS4_TP_BORROW=1 "${d[@]}"
run c16b-128k-b --no-restart --arg --prefill-chunk 16384 MAYA_DS4_TP_BORROW=1 "${d[@]}"
systemctl --user stop deepseek-1214.service && "$BASE/start.sh" 6
# Decode at depth before and after six conversations at once.
run seq-deep1 --no-restart --tests deep --depth 131072
run seq-team6 --no-restart --tests team --team 6
run seq-deep2 --no-restart --tests deep --depth 131072
run seq-code --no-restart --tests code,deep --depth 32768 --repeat 3
run prod-256k-b --no-restart --tests deep --depth 262144
run prod-mix-b --no-restart --tests mix --depth 32768 --mix 3
