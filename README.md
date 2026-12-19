# gfx906-inference

DeepSeek-V4.1-Flash-1214 with a 1M-token context on eight AMD Radeon Instinct MI60 cards (gfx906), served by
[Project Maya](https://github.com/mw00/project-maya)'s DS4 engine on ROCm. Six conversations at once, about
100 tokens/s single-stream decode (still about 90 at 257K tokens of context) and 800–950 tokens/s on cold prompt
reads, on a 2016-era dual-Xeon server with spinning disks and a 120 V circuit.

Two setups are documented, both measured on the same box:

- **Maya-M** (Maya's own quant, 172 GB): every expert fits in the 256 GB of VRAM. This is what the box runs.
- **unsloth UD-Q4_K_XL** (298 GB): DeepSeek's own FP4 expert weights, about a third of them in RAM. The closest to
  the original model; slower.

Everything needed to reproduce it is here: the start script and engine configs, the power cap service, the patches
for Maya, the benchmark harness, and every measurement.

```
deploy/   start.sh, engine configs (Maya-M, UD-Q4_K_XL), power/ (MI60 power cap service)
bench/    dsbench.py (benchmark), variant.py (restart with a changed setting and benchmark), variants.sh (every run),
          results.jsonl, maya-m-first.json (the first Maya-M config, for the Part 2 runs)
patches/  maya-v1.2.23-local.patch
docs/     hardware.md (box, power, PCIe faults), clients.md (six conversations, cache hit rate, agent settings)
```

## Results

Maya v1.2.23 with [mixa3607's gfx906 fusion patch](#fused-decode-kernels-on-gfx906), every card capped at 150 W,
`--parallel 6 --max-context 1048576`. Decode includes speculative decoding (DSpark drafter plus prompt lookup),
sampling at temperature 1.0. Tokens per second unless noted.

| Test | UD-Q4_K_XL, tuned | Maya-M, tuned | Change |
|---|---:|---:|---:|
| Decode, one stream, code | 81.2 | 100.2 | +23% |
| Decode, one stream, prose | 48.2 | 59.4 | +23% |
| Cold read, 32K-token prompt | 451 | 795 | +76% |
| Decode with 32K tokens in context | 79.9 | 94.8 | +19% |
| Cold read, 129K-token prompt | 498 (4 min 21 s) | 927 (2 min 20 s) | +86% |
| Decode with 129K tokens in context | 80.0 | 87.5 | +9% |
| Cold read, 257K-token prompt | – | 888 (4 min 52 s) | |
| Decode with 257K tokens in context | – | 91.7 | |
| Five conversations decoding at once, total | 87.5 | 100.4 | +15% |
| Six conversations decoding at once, total | – | 93.7 | |
| 32K cold read while three answers stream | 74 s | 59 s | |
| ... the answers' longest pause during it | 62–72 s | 17–29 s | |

Single-stream decode moves about ±8% between identical runs. The Maya-M 129K rows are the mean of five reads (decode
89–98 in four of them, 63 in one); the other rows are a mean of three runs or a single run, per-run numbers are in
`bench/results.jsonl`. Every Maya-M run starts with greedy questions with known answers and a passphrase hidden in
the middle of a fresh 32K prompt; all passed.

### Which quant

| Quant | Size (VRAM + RAM) | Fits 8× MI60 with six 1M slots | Distance from the original |
|---|---:|---|---|
| DeepSeek's release (≈ unsloth UD-Q8_K_XL) | 306 GB | no | – |
| **UD-Q4_K_XL** | 298 GB | no: ~91 GB of experts in RAM | the same FP4 expert values; dense weights Q8_0 instead of BF16 |
| UD-IQ3_XXS | ~233 GB | no, ~26 GB over | |
| UD-Q2_K_XL | ~199 GB | barely | |
| **Maya-M** (IQ3_XXS / IQ2_XXS experts, Q8_0 dense) | 172 GB | yes | KL divergence 0.086 |
| Maya-S | 149 GB | yes | KL 0.112, 98.5% of the original's test score |
| Maya-XS | 117 GB | yes | KL 0.200, 96.4% |

DeepSeek ships the 1214 experts in FP4, and UD-Q4_K_XL keeps them as MXFP4, the same 4-bit values; only the ~8 GB of
dense weights are rounded to 8 bits. For practical purposes it is the full model. Maya-M is the largest quant whose
experts all fit in VRAM next to six 1M-token conversations, and its KL divergence is below Maya-S's, which
keeps 98.5% of the original's score. KL figures are Maya's published ones.

## Part 2: Maya-M, every expert in VRAM

### Every setting tried

All Maya-M runs before `mm-nb` start from `bench/maya-m-first.json`: the tuned Q4 config with the Maya-M pack.
"fuse" is the engine built with the fusion patch.

| Run | Change | Code | Prose | 32K read | Decode @32K | 5 at once |
|---|---|---:|---:|---:|---:|---:|
| Q4, stock engine (now) | – | 78.2 | 48.0 | 456 | 77.1 | 87.0 |
| Q4, fuse | fusion patch | 74.4 | 47.3 | 451 | 77.7 | 85.2 |
| Q4, fuse-rf2 | + `DS4_ROUTE_FUSE=2` | 77.7 | 47.0 | 446 | 76.9 | 87.1 |
| Q4, fuse-rf1 | + `DS4_ROUTE_FUSE=1` | 76.5 | 49.5 | 451 | 79.5 | 85.3 |
| Q4, ilp | fusion patch, `-amdgpu-sched-strategy=max-ilp` | 68.8 | 44.5 | 427 | 71.4 | 78.0 |
| mm | Maya-M, stock engine | 94.0 | 58.9 | 626 | 78.4 | 98.0 |
| mm-fuse | fusion patch | 99.2 | 59.9 | 622 | 94.2 | 98.2 |
| mm-fuse-rf2 | + `DS4_ROUTE_FUSE=2` | 100.9 | 57.8 | 620 | 79.2 | 95.7 |
| mm-s10 | fuse, `DS4_SPLIT=10,21,9@0` | 98.8 | 60.1 | 634 | 94.9 | 100.0 |
| mm-s19 | fuse, `DS4_SPLIT=19,21` | 103.0 | 60.1 | 527 | 99.9 | 101.5 |
| mm-tp1-pipe | fuse, `--tp 1` (eight one-GPU stages), `MAYA_DS4_PIPE=1` | 55.2 | 38.3 | 357 | 52.9 | 54.2 |
| mm-dd1 | s10 + `MAYA_DS4_DRAFT_DEV=1` | 103.1 | 61.9 | 609 | 96.3 | 101.2 |
| mm-dd1-hf | + `MAYA_DS4_HOST_FREE_TP=1` | 103.6 | 58.7 | 630 | 96.4 | 101.8 |
| mm-nb | dd1, no `MAYA_DS4_TP_BORROW`, 16K chunks | 104.5 | 58.5 | 691 | 93.8 | 100.3 |
| mm-nb8 | dd1, no borrowing, `--prefill-chunk 8192` | 99.6 | 58.5 | 787 | 96.1 | 99.7 |
| **mm-nb4** | dd1, no borrowing, `--prefill-chunk 4096` | **101.1** | **58.7** | **819** | **95.6** | **100.0** |
| **production** | `deploy/maya-deepseek-1214-maya-m-hip.json` (= mm-nb4) | **100.2** | **59.4** | **795** | **94.8** | **100.4** |

| Run | 129K read | Decode @129K | 32K read beside three answers | Longest pause | Answer events/s during the read |
|---|---:|---:|---:|---:|---:|
| 4K chunks (five reads, two mixes) | 927 | 87.5 | 59 s | 17–29 s | 12.0 |
| 8K chunks (three reads) | 941 | 90.5 | 51 s | 22–27 s | 1.9 |
| 16K chunks + borrowing (two reads) | 876 | 95.2 | – | – | – |

### What made the difference

**1. The quant.** With every expert in VRAM nothing streams over PCIe during a prompt and nothing runs on the CPUs
during decode. This alone is +20–23% decode and +37% on reads with the Q4 settings unchanged (`mm`).

**2. A layer split that keeps every expert in VRAM** (`DS4_SPLIT=10,21,9@0`, `MAYA_DS4_DRAFT_DEV=1`). The automatic
split gave the first tensor-parallel group layers 0–11 and the second 12–39: the first group had 60 GB of VRAM free
while 20 GB of the second group's experts went to RAM. `10,21,9@0` gives group 1 layers 0–9 and 31–39 with the head,
group 2 layers 10–30, so both hold about 20 layers, and each runs 10 of the first 20 layers, the ones a long prompt
reads in full (DeepSeek-V4.1's prompt skip runs layers 20+ on the prompt's last rows only), so prompt chunks pipeline
evenly across the two groups. `19,21` decodes as fast but reads prompts 17% slower: group 1 then runs 19 of those 20
layers alone. `MAYA_DS4_DRAFT_DEV=1` moves the DSpark drafter's blocks from group 1's lead GPU to member 1, which had
2 GB more room, so the lead keeps every trunk expert. The ~200 experts left in RAM are the drafter's rarely routed
ones.

**3. No borrowing, small chunks** (no `MAYA_DS4_TP_BORROW`, `--prefill-chunk 4096`). With Q4, borrowing expert VRAM for
16K chunks was the biggest prompt-read gain, because every chunk streamed the RAM experts once. With nothing in RAM
there is nothing to stream, and borrowing only costs: after each long prompt 24 GB of lent experts are copied back
(3 s). 4K chunks read a 32K prompt 30% faster than 16K with borrowing, and they make Maya's read pieces 8K tokens
(chunk × 2 pipeline stages), so streaming answers keep writing while another conversation reads a long prompt: the
longest pause during a 32K read dropped from over a minute to 17–29 s. 8K chunks read long prompts about as fast
alone but let the answers through far less often (1.9 answer events/s during the read against 12).

**4. Fused decode kernels** (mixa3607's patch). +5% single-stream decode on Maya-M, where decode waits on the GPUs.
No change on Q4, where it waits on the CPU-side experts. Every fused path is compared bit for bit against the old
kernels on every GPU at load.

### What did not help

- `DS4_ROUTE_FUSE` 1 or 2 (fused router stage): within the noise.
- `-mllvm -amdgpu-sched-strategy=max-ilp`: −10% on everything.
- Eight one-GPU stages (`--tp 1`) with pipelined decode (`MAYA_DS4_PIPE=1`): half the speed. The same 15-row steps
  took 200 ms on the GPUs instead of 95, and pipelined steps only apply to rounds without drafts, so with DSpark on
  they never ran.
- `MAYA_DS4_HOST_FREE_TP=1`: no change.

### Why six conversations are not six times faster

Total throughput is about 100 tokens/s whether one conversation writes or six do; with six, each gets 16–17 tokens/s.
`MAYA_DS4_TRUNK_HOST_TIMING=1` shows why. A batched step of ~15 rows (five conversations' tokens and drafts) takes
~95 ms on the GPUs and 25–45 ms on the host (drafting, sampling). A single-stream step carries 5–6 rows (a token and
its drafts) and takes about 50 ms in all. The GPU time grows with the rows because the rows route to different
experts: with 384 routed experts per layer, five conversations' tokens rarely share them, so a 15-row step does
nearly three times the expert work of a 5-row one.

## Part 1: UD-Q4_K_XL, a third of the experts in RAM

### Every setting tried

| Run | Change from baseline | Code | Prose | 32K read | Decode @32K | 5 at once |
|---|---|---:|---:|---:|---:|---:|
| baseline (×2) | – | 79.2 | 46.4 | 296 | 72.3 | 85.3 |
| dspark | `MAYA_DS4_DSPARK_CUM=0.35` `DS4_DSPARK_SAMPLE=1` `--dspark-conf 0.35` | 77.7 | 45.7 | 303 | 69.9 | 87.5 |
| draftmax3 | `MAYA_DS4_DRAFT_MAX=3` | 74.0 | 45.7 | 316 | 78.0 | 78.7 |
| split | `DS4_SPLIT=10,20,10@0` | 70.8 | 43.9 | 373 | 62.9 | 80.7 |
| sdot4 | `DS4_INDEX_SDOT4=1` | 76.0 | 44.8 | 338 | 75.6 | 85.3 |
| ardma | `MAYA_DS4_FLOW_AR_DMA=1` `DS4_AR_HOST=4` | 73.9 | 43.8 | 297 | 68.7 | 85.7 |
| chunk8k | `MAYA_DS4_TP_BORROW=1` `--prefill-chunk 8192` | 78.5 | 42.0 | 409 | 68.0 | 86.0 |
| eng32 | `DS4_ENGRAM_THREADS=32` (from 8) | 75.5 | 43.3 | 295 | 70.2 | 85.6 |
| combo8k | sdot4 + chunk8k | 75.4 | 47.5 | 393 | 77.4 | 86.7 |
| combo16k | sdot4 + borrow + `--prefill-chunk 16384` | 79.2 | 47.6 | 443 | 74.8 | 86.5 |
| combo8k-dspark | combo8k + dspark | 80.7 | 48.7 | 447 | 61.8 | 88.7 |
| **final** | combo16k + dspark | **81.2** | **48.2** | **451** | **79.9** | **87.5** |

| Test | Baseline | Final |
|---|---:|---:|
| Cold read, 129K-token prompt | 321 (6 min 45 s) | 498 (4 min 21 s) |
| Decode with 129K tokens in context | 64.9 | 80.0 |
| 32K cold read while three answers stream | 264 (125 s) | 454 (74 s) |

### What made the difference

**1. Bigger prompt chunks on borrowed VRAM** (`--prefill-chunk 16384`, `MAYA_DS4_TP_BORROW=1`). About 30% of the
expert weights (90 GB) do not fit in VRAM and live in pinned RAM. Every prompt chunk streams those experts over
PCIe 3.0 once, so a chunk four times larger moves a quarter of the bytes per token. Normally the chunk buffers would
take VRAM from the experts for good and slow the decode. With borrowing, each GPU lends the last expert slots to the
prompt only while a prompt is read, then copies those experts back: 24 GB in about 3 s from the page cache. That copy
is why the start script locks every model file in RAM. From these disks the same copy would take minutes.

**2. The sparse-attention indexer on int8 dot products** (`DS4_INDEX_SDOT4=1`). A gfx906-only path that scores the
indexer's keys with the `sdot4` instruction. +14% on cold reads by itself. Answers change in the last bits like any
change in rounding would; no visible quality difference. Maya-M uses it too.

**3. Speculative decoding tuned for sampling at temperature 1** (`MAYA_DS4_DSPARK_CUM=0.35`,
`DS4_DSPARK_SAMPLE=1`, `--dspark-conf 0.35`). Drafts come from the drafter's distribution instead of its argmax, and a
window is verified only while the combined chance of keeping it stays above 35%. Same output distribution, a few
percent more tokens per step, mostly visible with several conversations running. Maya-M uses it too.

**4. Locking all model files in the page cache.** Not a speed setting on paper, but it is the reason restarts take
about 2 minutes instead of over an hour, and why borrowing (1) costs nothing.

### What did not help

- `MAYA_DS4_DRAFT_MAX=3`, which caps how many conversations draft per step: −8% total throughput with five
  conversations. On this box drafting pays off even at five.
- `DS4_SPLIT=10,20,10@0`: +26% on prompt reads, but −13% decode at depth and −5% with five conversations, because
  it moved more of the busy layers' experts to RAM. Bigger chunks gave more without the decode cost. (With Maya-M,
  where nothing is in RAM, a split like this is exactly what helps.)
- All-reduce over DMA or host sums (`MAYA_DS4_FLOW_AR_DMA`, `DS4_AR_HOST`) and more Engram threads: no change.
- `DS4_LENT_RAM_GB` (pinned copies of borrowed experts): applies only to layers on one GPU, so it does nothing with
  tensor-parallel groups. Locking the files covers the same need.

With Q4, the price of 16K chunks is that streaming answers pause for 62–72 s while another conversation reads a
32K prompt (Maya's read pieces are 32K tokens). For interactive chat next to a heavy agent on Q4, drop
`MAYA_DS4_TP_BORROW` and `--prefill-chunk`.

## Fused decode kernels on gfx906

Stock Maya refuses the fused decode kernels on wave64 builds: `DS4_HC_FUSE` and `DS4_ROUTE_FUSE` stop the start,
and `DS4_DECODE_TRIM` stays at 12 instead of 15.
[mixa3607's ML-gfx906 fusion patch](https://github.com/mixa3607/ML-gfx906/blob/master/project-maya/build-context/patch/v1.2.22/001-gfx906-fusion.patch)
removes those guards and turns the HIP defaults on for gfx906 too (thanks to @mixa3607). It is written for v1.2.22
and applies cleanly to v1.2.23. With it the log shows `DS4_DECODE_TRIM=15` and an `HC fuse check` plus a
`DS4_DECODE_TRIM check` per GPU at load ("every guard intact"); `DS4_ROUTE_FUSE` stays opt-in. Measured effect: see
Part 2.

`MAYA_DS4_GRAPHS` (decode windows replayed as graphs) is a separate matter: Maya keeps it off on every HIP build.

## How the model sits on the box

| Piece | Maya-M | UD-Q4_K_XL |
|---|---|---|
| Attention, shared weights | VRAM, two tensor-parallel groups of four GPUs (`--tp 4`) | same |
| Routed experts | all in VRAM: 19–22 GB per card | 25–27 GB per card in VRAM, 4,829 experts (90 GB) in pinned RAM on both NUMA nodes |
| Engram tables (Q6_K) | RAM, page cache locked, 2× 81 GB | same |
| DSpark drafter (IQ2_XXS experts, Q8_0 dense) | VRAM of member 1 of group 1 | VRAM of group 1's lead |
| KV for six 1M-token conversations | VRAM, reserved at load, 0.49 GB per card per conversation | same |
| Free VRAM per card with everything loaded | 3–6 GB | ~1.5 GB |

`MAYA_DS4_TP_GGUF_UNEVEN=1` splits each expert's 2304-wide FFN in 256-value blocks (768/512 per member) so a
GGUF quantization can be tensor-parallel at all. `DS4_REQUIRE_ALL_RAM=1` with `--mmap-experts off` makes the start
fail rather than leave any expert on disk.

## Stack

- Ubuntu 22.04.5, kernel 6.8, amdgpu-dkms 6.10.5 (from the ROCm 6.3 driver repository)
- ROCm from a [TheRock](https://github.com/ROCm/TheRock) nightly build that includes gfx906 (10.3.0a20261126),
  unpacked into `$BASE/rocm`. No system ROCm install; Maya needs only ROCm's clang, HIP runtime and libraries in one
  tree.
- Project Maya v1.2.23 with mixa3607's fusion patch, engine built for HIP gfx906
- Models:
  - Maya-M from [peasantsmith/DeepSeek-V4.1-Flash-1214-Maya-GGUF](https://huggingface.co/peasantsmith/DeepSeek-V4.1-Flash-1214-Maya-GGUF)
  - [unsloth/DeepSeek-V4.1-Flash-1214-GGUF](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF)
    `UD-Q4_K_XL`
  - shared by both: the Q6_K Engram tables, DSpark drafter and vision tower from the same peasantsmith repository
  - Maya's manifest `tools/ds4/download_1214.json` pins the revisions and checksums
- vmtouch for page-cache locking

## Deploy

Paths below use `BASE=/opt/gfx906`. Maya-M needs about 335 GB of model files (UD-Q4_K_XL another 300 GB); the disks
only matter for the first load.

1. **Power cap** (120 V only, see `docs/hardware.md`):

   ```sh
   sudo install -m 755 deploy/power/mi60-power-cap /usr/local/sbin/
   sudo install -m 644 deploy/power/mi60-power-cap.service /etc/systemd/system/
   sudo systemctl daemon-reload && sudo systemctl enable --now mi60-power-cap.service
   ```

   On 200–240 V, remove the cap check from `start.sh` instead.

2. **ROCm**: unpack a TheRock dist tarball whose `share/therock/dist_info.json` lists gfx906 into `$BASE/rocm`.

3. **Maya**, with the fusion patch:

   ```sh
   git clone https://github.com/mw00/project-maya $BASE/maya
   cd $BASE/maya && git checkout v1.2.23
   curl -fsSLO https://raw.githubusercontent.com/mixa3607/ML-gfx906/master/project-maya/build-context/patch/v1.2.22/001-gfx906-fusion.patch
   git apply 001-gfx906-fusion.patch
   git apply /path/to/gfx906-inference/patches/maya-v1.2.23-local.patch   # optional, see below
   ./maya.sh --help                                  # the first run creates .venv with Maya's Python dependencies
   .venv/bin/cmake -S . -B build-hip -G Ninja -DCMAKE_BUILD_TYPE=Release \
       -DMAYA_ENABLE_HIP=ON -DMAYA_PREFILL_MMQ=ON -DCMAKE_HIP_ARCHITECTURES=gfx906 -DGPU_TARGETS=gfx906 \
       -DCMAKE_PREFIX_PATH=$BASE/rocm -DCMAKE_HIP_COMPILER=$BASE/rocm/llvm/bin/clang++
   .venv/bin/cmake --build build-hip --target maya-ds4
   ```

   The build takes about five minutes on 20 cores.

4. **Model files** into `$BASE/models/DeepSeek-V4.1-Flash-1214-GGUF/`. The Engram tables, drafter and vision tower
   first (both quants use them), then Maya-M, then optionally UD-Q4_K_XL:

   ```sh
   M=$BASE/models/DeepSeek-V4.1-Flash-1214-GGUF
   R=peasantsmith/DeepSeek-V4.1-Flash-1214-Maya-GGUF
   hf download $R --include 'Maya-XS/*-0000[45]-of-00005.gguf' 'dspark/*' 'vision/*' --local-dir $M
   mkdir -p $M/Engram-Q6_K && mv $M/Maya-XS/*.gguf $M/Engram-Q6_K/

   hf download $R --include 'Maya-M/*-0000[1-4]-of-00006.gguf' --local-dir $M
   cd $BASE/maya && .venv/bin/python tools/ds4/pack_gguf.py --model $M/Maya-M --engram $M/Engram-Q6_K \
       --without DeepSeek-V4.1-Flash-1214-Maya-M-IQ3_XXS-00005-of-00006.gguf \
                 DeepSeek-V4.1-Flash-1214-Maya-M-IQ3_XXS-00006-of-00006.gguf \
       --drafter $M/dspark/dspark-xs2.json --vision $M/vision

   hf download unsloth/DeepSeek-V4.1-Flash-1214-GGUF --include 'UD-Q4_K_XL/*' \
       --exclude '*00008-of-00009.gguf' --local-dir $M
   .venv/bin/python tools/ds4/pack_gguf.py --model $M/UD-Q4_K_XL \
       --engram $M/Engram-Q6_K --without DeepSeek-V4.1-Flash-1214-UD-Q4_K_XL-00008-of-00009.gguf \
       --drafter $M/dspark/dspark-xs2.json --vision $M/vision
   ```

   Maya-M's shards 5–6 and unsloth's shard 8 hold only Engram tables; the separate Q6_K tables replace them, which
   saves 160 GB and 80 GB.

5. **Start**:

   ```sh
   cp deploy/start.sh $BASE/start.sh
   cp deploy/maya-deepseek-1214-*-hip.json $BASE/maya/
   sudo apt install vmtouch
   $BASE/start.sh 6                              # Maya-M
   journalctl --user -u deepseek-1214 -f        # "Locked ..." lines, then Maya's log
   curl -s http://127.0.0.1:8080/health
   ```

   The first start reads about 330 GB from disk. After that, `systemctl --user stop deepseek-1214 &&
   $BASE/start.sh 6` is back in about 2 minutes. For UD-Q4_K_XL:
   `MAYA_CONFIG=$BASE/maya/maya-deepseek-1214-ud-q4_k_xl-hip.json $BASE/start.sh 6`. The start script locks the
   files of whichever quant the config points at.

### Engine config

`deploy/maya-deepseek-1214-maya-m-hip.json`. The settings that are not Maya defaults:

| Setting | Why |
|---|---|
| `--tp 4`, `DS4_FLOW_TP=1`, `MAYA_DS4_TP_GGUF_UNEVEN=1` | two tensor-parallel groups of four, each member streaming its own part of the experts a prompt picks |
| `DS4_SPLIT=10,21,9@0`, `MAYA_DS4_DRAFT_DEV=1` | every trunk expert in VRAM, prompt layers even across both groups (Part 2) |
| `--prefill-chunk 4096`, no `MAYA_DS4_TP_BORROW` | fastest reads with everything in VRAM, 8K read pieces so answers keep streaming (Part 2) |
| `--mmap-experts off`, `DS4_REQUIRE_ALL_RAM=1`, `DS4_COPY_NUMA=2`, `DS4_FLOW_COPY_DMA=1` | any expert outside VRAM copied to pinned RAM on both sockets and DMA'd from there |
| `DS4_INDEX_SDOT4=1` | gfx906 int8 indexer |
| `--dspark on`, `--dspark-conf 0.35`, `MAYA_DS4_DSPARK_CUM=0.35`, `DS4_DSPARK_SAMPLE=1`, `MAYA_DS4_DRAFT_COST=0` | speculative decoding tuned for temperature 1 |
| `DS4_YOCO_FLOW=1` | the YOCO prompt skip on the layer split as well |
| `DS4_EG_LATE=0` | with six conversations, starting the layers before every Engram row arrived caused stalls |
| `ROCBLAS_USE_HIPBLASLT=0`, `DS4_LT=0` | hipBLASLt has no gfx906 kernels |
| `HSA_ENABLE_SDMA=1` | DMA engines for host copies |
| `--parallel 6`, `MAYA_DS4_SLOT_*`, `MAYA_DS4_READ_SLOTS=2`, `MAYA_DS4_READ_SHARE=20` | six conversations, kept across restarts; two prompt reads take turns, running answers keep 20% of the time while one is read |
| `MAYA_DS4_RESTORE_POINTS=12`, `MAYA_DS4_HISTORY_MARKS=1`, `MAYA_DS4_PREFIX_KEEP=8` | cache hits for agents, see `docs/clients.md` |
| `MAYA_DS4_LOAD_DROP_CACHE=0` | keep the locked page cache |
| `--reserve-mib 1536` | VRAM headroom per card for the start and the requests |

`deploy/maya-deepseek-1214-ud-q4_k_xl-hip.json` is the tuned Q4 config: no split, `--prefill-chunk 16384` with
`MAYA_DS4_TP_BORROW=1`, otherwise the same.

### The local patch

`patches/maya-v1.2.23-local.patch` adds `MAYA_DS4_HISTORY_MARKS` (extra restore points before the last turn of a
rebuilt chat) and fixes the dashboard's live speed and context readouts. Without it the configs still run; the
history-marks variable is simply ignored. Upstream: [mw00/project-maya#1828](https://github.com/mw00/project-maya/pull/1828).

## Benchmarks

```sh
cd bench
BASE=/opt/gfx906 python dsbench.py --label mine --out results.jsonl                       # code, prose, deep 32K, team of 5
BASE=/opt/gfx906 python dsbench.py --label mine --out results.jsonl --tests check,deep --depth 131072
BASE=/opt/gfx906 python dsbench.py --label mine --out results.jsonl --tests team --team 6
BASE=/opt/gfx906 python dsbench.py --label mine --out results.jsonl --tests mix --mix 3
BASE=/opt/gfx906 python variant.py try1 --arg --prefill-chunk 8192 --repeat 3
BASE=/opt/gfx906 python variant.py try2 --config $BASE/maya/maya-deepseek-1214-ud-q4_k_xl-hip.json --exe /path/to/maya-ds4
python summarize.py results.jsonl
```

`variant.py` copies the engine config (the Maya-M one unless `--config` names another) with the changes given
(`KEY=VALUE`, `KEY=-` to remove, `--arg FLAG VALUE`, `--arg FLAG -`, `--exe PATH` for another engine binary),
restarts the service on the copy, waits for health and runs the benchmark. The configs in use are never edited.
`check` asks greedy questions with known answers and hides a passphrase in the middle of a fresh prompt of
`--depth` tokens; a wrong kernel fails it before its speed gets counted. Long prompts are built from Maya's own
source code with a random header, so every deep test is a cold read. `bench/variants.sh` lists every run behind
`results.jsonl`.

## License

MIT. Maya is MIT licensed by its authors; the model weights carry their own licenses.
