#!/usr/bin/env bash
# The runs behind bench/results.jsonl, in the order they were made. Each restarts the engine on a copy of the
# production config with the given changes (about 2.5 minutes with the model files locked in RAM) and benchmarks it.
set -u
cd "$(dirname "$0")"
run() { echo "=== $1 $(date +%T)"; python -u variant.py "$@" || echo "FAIL $1"; }

run baseline
run dspark MAYA_DS4_DSPARK_CUM=0.35 DS4_DSPARK_SAMPLE=1 --arg --dspark-conf 0.35
run draftmax3 MAYA_DS4_DRAFT_MAX=3
run split DS4_SPLIT=10,20,10@0
run sdot4 DS4_INDEX_SDOT4=1
run ardma MAYA_DS4_FLOW_AR_DMA=1 DS4_AR_HOST=4
run chunk8k MAYA_DS4_TP_BORROW=1 --arg --prefill-chunk 8192
run eng32 DS4_ENGRAM_THREADS=32

P=(DS4_INDEX_SDOT4=1 MAYA_DS4_TP_BORROW=1)
D=(MAYA_DS4_DSPARK_CUM=0.35 DS4_DSPARK_SAMPLE=1 --arg --dspark-conf 0.35)
run combo8k "${P[@]}" DS4_LENT_RAM_GB=14 --arg --prefill-chunk 8192 --repeat 3
run combo16k "${P[@]}" DS4_LENT_RAM_GB=28 --arg --prefill-chunk 16384 --repeat 3
run combo8k-dspark "${P[@]}" DS4_LENT_RAM_GB=14 --arg --prefill-chunk 8192 "${D[@]}" --repeat 3
run baseline2 --repeat 3

F=("${P[@]}" --arg --prefill-chunk 16384 "${D[@]}")
run final "${F[@]}" --repeat 3
run final-128k "${F[@]}" --no-restart --tests deep --depth 131072
run baseline-128k --tests deep --depth 131072

# Answers streaming while a 32K prompt is read. These three ran after the final settings became the production
# config, so the 8K and baseline runs remove settings instead of adding them.
run final-mix --no-restart --tests mix --depth 32768 --mix 3
run chunk8-mix --arg --prefill-chunk 8192 --tests mix --depth 32768 --mix 3
run base-mix DS4_INDEX_SDOT4=- DS4_DSPARK_SAMPLE=- MAYA_DS4_DSPARK_CUM=- MAYA_DS4_TP_BORROW=- \
    --arg --prefill-chunk - --arg --dspark-conf - --tests mix --depth 32768 --mix 3
