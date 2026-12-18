# shale-t4 — Shale v0.8 tuned for a single NVIDIA Tesla T4 / T4G 16 GB (`sm_75`, 70 W)

**[中文文档 (README_ZH.md)](README_ZH.md) · [English]**

Run **Qwen4-35B-A3B** (MoE, 40 layers, 10,240 routed experts) on **one NVIDIA Tesla T4 / T4G
(16 GB GDDR6, 70 W, 40 SM, Turing `sm_75`)** with **1,744 – 1,938 tok/s prefill** and **54 – 118 tok/s decode**,
up to 32K context without a speed cliff. Web UI and OpenAI-compatible API included.

| Search anchors | |
|---|---|
| GPU | NVIDIA Tesla T4 (`10de:1eb8`) · Tesla T4G (`10de:1eb4`) · 16 GB · 70 W TDP · 40 SM · TU104 · Turing `sm_75` |
| Model | Qwen4-35B-A3B — GSQ-RCO IQ3_XXS or UD-IQ4_XS (GGUF) |
| Engine | Shale v0.8.0 (`strata-poly`, CUDA 12.x / 13.x, Linux), branch `t4-prefill-opt` |
| Results | Prefill 1,744 – 1,938 tok/s · decode 54 – 118 tok/s · no cliff to 32K · zero accuracy loss (`meanKLD = 0`, `ΔPPL = 0.000%`) |
| Hardware playbooks | T4G 1/4-rate Tensor Core unlock · ECC off for +1 GiB VRAM and more bandwidth |

---

## TL;DR

- **Same `sm_75` as an RTX 2080 Ti, completely different bottleneck.** The T4 / T4G has 40 SM (a 2080 Ti has 68 / 92),
  **16 GB instead of 22 GB**, about half the memory bandwidth, a **70 W power limit with no external power connector**,
  and it is a **single card** (no NVLink, no `--tp 2`). Upstream Shale keeps all 10,240 experts resident on two cards;
  on a T4 only **66 – 92 %** of the experts fit, the rest stream from SSD — so the work here is about the expert
  paging path, the KV ring and the power wall, not about tensor-core parallelism.
- **GSQ-RCO IQ3_XXS is the daily driver** (fastest decode, 99 %-class expert residency). **UD-IQ4_XS** is the
  quality-first line (add DFlash2 for code / JSON).
- **Two hardware unlocks, both measured:** T4G ships with its Tensor Cores at 1/4 rate (FP16 14.9 → 41.2 TFLOPS after the unlock);
  ECC is on by default and costs 1 GiB (15,360 → 16,384 MiB).
- **Four software fixes matter** (PLE row prefetch, the KV wrap-around corruption fix, `--kv-resident 65536`, the MTP narrow-ring workaround).
  They are all in the serve scripts — you only need to know them when something breaks.
- **Everything was measured on real hardware**, on one card, at 70 W. Numbers that did not hold up are listed in
  [Dead ends](#6-dead-ends-do-not-repeat).

## 1. Why the T4 / T4G is its own problem

| | Tesla T4 / T4G | Upstream Shale v0.8 target (for contrast only) |
|---|---|---|
| SM count | **40** (T4G: 40 of 48; the missing 8 are fuse-disabled, see §3.1) | 68 – 92 per card, two cards |
| VRAM | **16 GB** (15,360 MiB with ECC on) | 22 GB × 2 |
| Power | **70 W**, slot power only, hit continuously during prefill | 250 W |
| Experts | **UD 6,756 / 10,240 · IQ3 9,632 / 10,496 resident in VRAM**, the rest in pinned host RAM | 10,240 / 10,240 resident |
| Context | 32K measured, `--max-context 131072` | up to 1M in VRAM |

Two consequences drive every optimisation below:

1. **Half-resident MoE.** With experts streaming from disk, any SSD page-fault stall lands directly in your time-to-first-token.
   The first win was removing those stalls (§3.3), not making kernels faster.
2. **The 70 W wall.** During prefill the card sits at 70 W and the SM clock floats between 1290 and 1590 MHz depending on how
   power-hungry the running kernel is — the tensor cores are often waiting for power. Gains come from **fewer instructions and less
   energy per token**, not from more parallelism.

## 2. Measured results

Setup: one T4G, Tensor Core unlock applied, **ECC off (16,384 MiB)**, 70 W, model on NVMe, fresh process,
`--prompt-batch 2048`, `--stage-ring 1`, no expert profile, experts not frozen, `--temperature 0`, 128 generated tokens.
Prefill = prompt processing speed; decode = generation speed. **Decode depends strongly on content** (draft acceptance ranged
17 – 93 %) and run-to-run variance is about ±20 %.

### Prefill (tok/s, `--kv-resident 65536`, cold read = first read from disk in a new process)

| Line | 2K | 4K | 8K | 16K | 32K |
|---|---|---|---|---|---|
| **GSQ-RCO IQ3_XXS** | 1783 | 1882 | 1924 | **1938** | **1913** |
| **UD-IQ4_XS** | 1744 | 1828 | 1840 | 1828 | 1779 |
| Upstream Strata 0.2.33, same card | 806 – 840 (page cache warm) | | | | |

Warm and cold prefill are within 1 % (IQ3 2K 1778 – 1784, 32K 1837 – 1903; UD 2K 1800 – 1808, 32K 1714 – 1742).
The upstream row was measured over HTTP with different content and drafting off — an order-of-magnitude reference, not a like-for-like run.

### Decode (tok/s, same setup)

| Line | 2K | 8K | 16K | 32K |
|---|---|---|---|---|
| **GSQ-RCO IQ3_XXS** | **117** (warm 118) | 79 (warm 108) | 87 | 75 (warm 77) |
| **UD-IQ4_XS** | 58 (warm 61) | 50 (warm 57) | 53 (warm 54) | 56 (warm 52 – 56) |
| Upstream Strata 0.2.33, same card | 17 – 27 | | | |

**No cliff to 32K.** Before `--kv-resident 65536`, prefill fell off a cliff at 16K:
UD **400 → 1780** tok/s, IQ3 **409 → 1890** (+345 % / +362 %); 32K went from 396 / 404 to 1725 / 1845.

### Four real Chinese workloads (decode tok/s, 11 prompts, 512 tokens, official chat template, `--kv-resident 131072`)

| Line | Creative writing | Structured JSON / tables / YAML | Code | Multi-turn chat | Median of 11 |
|---|---|---|---|---|---|
| UD-IQ4_XS | 61.4 | 70.7 | 64.3 | 63.0 | 63.8 |
| GSQ-RCO IQ3_XXS | 74.8 | **113.3** | **115.7** | 100.1 | **106.4** |

### Zero accuracy loss (teacher forcing, frozen experts, `--kv-resident` 8192 → 65536)

| Line | Positions | Top-1 agreement | meanKLD | ΔPPL |
|---|---|---|---|---|
| UD-IQ4_XS | 1800 | **1.0000** | **0** | **0.000 %** |
| GSQ-RCO IQ3_XXS | 1800 | **1.0000** | **0** | **0.000 %** |

65536 and 8192 take the same ring path, only a longer ring; output is bit-identical while the ring does not wrap.
The 16K / 32K gain comes entirely from "no longer wrapping".

## 3. T4 / T4G playbook — what saves you the dozens of hours

### 3.1 Hardware unlock #1 — T4G ships with 1/4-rate Tensor Cores (`10de:1eb4`, T4G only)

We measured it: the T4G (TU104) leaves the factory with its Tensor Cores in an `SS0/SS1` **soft-locked state at 1/4 rate**.
Same card, 70 W:

| Metric | Locked | Unlocked |
|---|---|---|
| Key MMA instruction latency | 32 cyc | **9.8 cyc** |
| FP16 throughput | 14.9 TFLOPS | **41.2 TFLOPS** |
| INT8 throughput | 32.5 TOPS | **71.4 TOPS** |

- **Patch:** [`extras/t4g-gpu-unlock/t4g-1eb4-flr-bypass.patch`](extras/t4g-gpu-unlock/t4g-1eb4-flr-bypass.patch) — two files on top of
  [`Zagitta/gpu-unlock`](https://github.com/Zagitta/gpu-unlock) `326ba8f`: `recipes.c` registers `0x1eb4` as a `TU104` card, and
  `unlock_610.c` exempts the `turing_layout` family from the `PCI_EXP_DEVCAP_FLR` check (stock PR #294 rejects the T4G with `error=-95`
  because the card does not advertise `FLReset+`, although Turing never uses FLR anyway).
- **It runs in the initramfs before the NVIDIA driver binds the card.** Nothing is flashed; the change is re-applied on every boot.
- **Safe procedure (details in [`extras/t4g-gpu-unlock/README.md`](extras/t4g-gpu-unlock/README.md)):**
  1. Back up `initrd` and the GRUB config to another disk.
  2. Confirm a stock (unlocked) fallback boot entry actually boots.
  3. Apply the patch, `make install`, add `gpu_unlock.targets=all`, regenerate GRUB / initramfs.
  4. **Power-cycle cold boot** (cut power ~30 s). A warm reboot was not verified.
  5. Check `dmesg | grep -i gpu_unlock` for no `error=-95`, then re-run your MMA benchmark.
- **Do not chase the missing 8 SMs.** The T4G exposes 40 of the 48 SMs of a full TU104. We read the fuse state (`NV_FUSE`):
  GPC 5 was disabled by **one-time-programmable hardware fuses at the factory**. It is not a register lock, no software can restore it,
  and at 70 W it would not pay off anyway. Claims of "unlock all 48 SMs" need reproducible evidence.

### 3.2 Hardware unlock #2 — turn ECC off (every T4 / T4G: +1 GiB VRAM, more bandwidth)

```sh
sudo nvidia-smi -e 0     # off; needs a reboot. Restore with: sudo nvidia-smi -e 1
```

| | ECC on (factory default) | ECC off |
|---|---|---|
| Usable VRAM | 15,360 MiB | **16,384 MiB** |
| Effective memory bandwidth | baseline | **+6 – 10 %** |
| Resident experts | UD 6,170 / IQ3 8,804 | **UD 6,756 (+586) / IQ3 9,632 (+828)** — runtime VRAM expert hit rate **95.7% (UD) / 99.7%–99.8% (IQ3)** |

You lose memory error correction: fine for single-node inference, keep ECC on for long training runs.
**All numbers in this README were measured with ECC off.** On a half-resident MoE, 1 GiB is not a luxury — it is
experts that no longer page in from SSD.

### 3.3 Software: the four fixes that matter

| Fix | Symptom without it | What it does |
|---|---|---|
| **`FAST_PLE` + engram-Q8_0 row prefetch** | 1 – 2.8 s SSD page-fault stall on a cold read | Prefetches the PLE rows for the prompt during model load, on a dedicated thread that keeps the NVMe queue full, and hides the prefetch behind loading and the previous call. Cold and warm start within 1 %; output unchanged (0 ULP) |
| **`UVA QSA` wrap-around corruption root fix** | IQ3: crash at 8K · UD: **silently wrong answers** at 8K | After the KV ring wraps, the UVA QSA hot/cold ring path read corrupted data. Fixed at the root — no workaround |
| **`--kv-resident 65536`** | Prefill cliff at 16K: ~400 tok/s | Keeps the ring from wrapping up to 32K. Bit-identical output (table above) |
| **`STRATA_MTP_KV_WINDOW=0`** (IQ3 only) | `draft: an illegal memory access` on the first wrap of the MTP narrow ring during decode | Disables the MTP narrow ring; draft acceptance stays high after wrap-around. Root cause not found — it does not reproduce under compute-sanitizer or cuda-gdb. PRs welcome |

Also ported: **`--control-vector-scaled`** now runs inside the whole CUDA Graph (project mode, per-layer direction:
`--cvec-mode project --cvec-dir per-layer`), at about 1 % cost. Off by default, zero cost.

**Why 65536 and not 131072:** 131072 decodes faster at 32K (UD 57.7 / IQ3 83.5 vs 52.2 / 61) but IQ3 2K decode drops from 118 to
81 – 94 (−25 %, 5 runs) and UD 2K prefill −2.5 %. Most chat sessions stay under 4K, so 65536 is the default. For long documents set
`KV_RESIDENT=131072`, knowing it is **not bit-identical** (a different path; 139 / 199 more resident experts).

**DFlash2 — only where it pays.** The optional draft model (`RadixArk/Qwen4-35B-A3B-Dflash2`, 660 MiB VRAM):

| Line | Built-in MTP | DFlash2 | Creative | Structured | Code | Multi-turn |
|---|---|---|---|---|---|---|
| UD-IQ4_XS | 63.8 | **72.1 (+13 %)** | 61.4 → 60.9 | 70.7 → **86.4** | 64.3 → **80.0** | 63.0 → 67.7 |
| GSQ-RCO IQ3_XXS | **106.4** | 80.5 (**−24 %**) | 74.8 → 67.1 | 113.3 → 95.4 | 115.7 → 100.1 | 100.1 → 73.9 |

- **IQ3: keep the built-in MTP.** Switching to DFlash2 loses 24 %.
- **UD: enable DFlash2 (`DFLASH2=1`) for code / JSON / tables**, not for prose.
- Speculative output is verified token by token by the target model, so the draft model does not change the answer distribution.

### 3.4 Determinism note

With experts not frozen, expert placement changes with usage and two greedy runs of the same configuration **may not be
character-identical**. This is existing engine behaviour, not something this branch introduced.

## 4. Quick Start

### 4.1 Requirements

- One Tesla T4 / T4G 16 GB, Linux, NVMe strongly recommended
- CUDA 12.x / 13.x, CMake, Ninja, a C++17 compiler
- Python with `jinja2 regex psutil numpy` for the server (use a venv)
- Model files (not in this repository):

| Line | Files |
|---|---|
| GSQ-RCO IQ3_XXS | Trunk GGUF (two shards) |
| UD-IQ4_XS | Trunk GGUF + engram-Q8_0 PLE GGUF |
| Both | `qwen4-draft-80512-bilingual.bin` (build it with upstream `tools/build_draft_vocab.py`) · tokenizer directory |

### 4.2 Which model

| Pick | When |
|---|---|
| **GSQ-RCO IQ3_XXS** (`serve-iq3-xxs.sh`, port 8081) | Daily chat, code, fastest decode — the default |
| **UD-IQ4_XS** (`serve-ud-iq4xs.sh`, port 8080) | Answer quality first, or you want a control vector |

### 4.3 Build and run

```sh
git clone -b t4-prefill-opt https://github.com/fangtang951210/shale-t4 && cd shale-t4
bash scripts/t4/build-sm75.sh                 # -> build-sm75/strata-poly (log: build-sm75/build.log)

export SHALE_DIR=$PWD
export SHALE_BIN=$PWD/build-sm75/strata-poly
export PYTHON=/path/to/venv/bin/python
export TOKENIZER=/path/to/models/tokenizer
export DRAFT_VOCAB=/path/to/models/qwen4-draft-80512-bilingual.bin
export STATE_DIR=/path/to/shale-state           # run config, logs, pid

# GSQ-RCO IQ3_XXS
MODEL_PATH=/path/to/models/IQ3_XXS-00001-of-00002.gguf ./scripts/t4/serve-iq3-xxs.sh start

# UD-IQ4_XS
MODEL_PATH=/path/to/models/trunk40-UD-IQ4_XS.gguf \
PLE_GGUF=/path/to/models/Qwen4-35B-A3B-engram-Q8_0.gguf_file \
  ./scripts/t4/serve-ud-iq4xs.sh start
```

`start` runs in the foreground (Ctrl-C stops and releases VRAM); `DAEMON=1 <script> start` runs it in the background.
Other subcommands: `stop` (stops and confirms VRAM back to 0) · `status` · `restart` · `logs`.

- **Web UI:** `http://<YOUR_HOST_IP>:8081/` — the upstream Web UI; the monitor panel is under **Monitor**.
- **API:** `GET /health` · `GET /status` · `GET /metrics` · `/metrics/prometheus` · `GET /v1/models` ·
  `POST /v1/chat/completions` (supports `stream: true`) · `POST /v1/messages` · `/v1/completions` · `/v1/responses`

```sh
curl http://<YOUR_HOST_IP>:8081/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b-gsq-rco-iq3xxs-t4","messages":[{"role":"user","content":"Introduce yourself in one sentence."}],"max_tokens":200}'
```

Responses carry `usage` and `timings` (prefill / decode speed, draft acceptance). With `API_KEY` set, add `-H "Authorization: Bearer <key>"`.

### 4.4 Environment variables

| Variable | Default | Description |
|---|---|---|
| `HOST` / `PORT` | `0.0.0.0` / `8081` (UD: `8080`) | Listen address and port. Use `HOST=127.0.0.1` for local-only |
| `API_KEY` | empty | Set to require `Authorization: Bearer <key>`; recommended when bound to `0.0.0.0` |
| `CTX` | `131072` | `--max-context` |
| `KV_RESIDENT` | `65536` | VRAM-resident KV rows. `131072` favours long documents (see §3.3) |
| `CVEC` | `0` | `1` = projected control vector, needs `CVEC_PATH`; optional `CVEC_SCALE`, `CVEC_LAYERS` (default `8,33`) |
| `PROFILE` | `0` | `1` = choose resident experts from an expert profile, needs `PROFILE_PATH`; `PROFILE_RW=1` allows write-back |
| `EAGER` | `0` | `1` = `CUDA_MODULE_LOADING=EAGER`: 2K prefill +6 – 7 %, not bit-identical |
| `DFLASH2` | `0` (UD only) | `1` = DFlash2 draft model, `DFLASH2_DIR` = directory with `model.safetensors` + `config.json` |
| `MTP_SLIM` | `0` (IQ3 only) | `1` = restore the engine-default MTP narrow ring (crashes at 8K context; debugging only) |
| `STAGE_RING` | `1` | `0` = drop `--stage-ring 1` |
| `SANDBOX` | `0` | `1` = start the server in a mount namespace with `$HOME` read-only |

The engine's `STRATA_*` tuning flags are set inside the serve scripts; you do not need to export them by hand.
The upstream `presets/tesla-t4-16gb.sh` is an older VRAM-budget reference (`--kv-resident 8192`, not benchmarked) — prefer the serve scripts.

## 5. Repository map (T4 entry points)

| Path | What |
|---|---|
| [`README.md`](README.md) · [`README_ZH.md`](README_ZH.md) | This document, English and Chinese |
| [`scripts/t4/build-sm75.sh`](scripts/t4/build-sm75.sh) | Build `strata-poly` with real SASS for `sm_75` (`CMAKE_CUDA_ARCHITECTURES=75-real`) |
| [`scripts/t4/serve-iq3-xxs.sh`](scripts/t4/serve-iq3-xxs.sh) · [`serve-ud-iq4xs.sh`](scripts/t4/serve-ud-iq4xs.sh) | One-shot launchers: Web UI + OpenAI-compatible API with the measured flags baked in |
| [`extras/t4g-gpu-unlock/`](extras/t4g-gpu-unlock/) | T4G Tensor Core unlock patch and safe deployment guide (**GPL-2.0-only**) |
| [`terminal/serve/server.py`](terminal/serve/server.py) | Upstream HTTP server / Web UI |
| [`presets/tesla-t4-16gb.sh`](presets/tesla-t4-16gb.sh) | Upstream T4 reference preset (not benchmarked) |
| [`docs/upstream/`](docs/upstream/) | Original upstream READMEs, archived |
| `engine/` | Engine sources |

## 6. Dead ends — do not repeat

Each was A/B tested on the same 16 GB card and **not merged**:

| Idea | Looks like | Actually | Why rejected |
|---|---|---|---|
| **`i8m` issue / latency bound at 70 W** | More warps / more parallelism helps | All MoE int8 launches are issue- and latency-bound, not tensor- or memory-bound: IMMA pipeline active 5 – 16 %, SM throughput 20 – 37 %, DRAM 25 – 50 %. The card is pinned at 70 W | Optimise instructions and energy per token; extra parallelism only draws more power |
| k128 IQ AoS (`STRATA_PF_I8M_K128` bit 7) | 30 extra kernel instances, STACK = 0, LOCAL = 0 | IQ3 4K prefill 1972 → 1900 (**−3.6 %**) | Negative |
| Whole-layer SoA (IQ3, `STRATA_T4_SOA_LAYERS=1`) | Prefill +4.9 %, decode 86 → 118 | meanKLD 0.215 (2K) / 0.321 (4K), TF perplexity **+396 % / +4883 %**, Top-1 62 % / 47 %, **NaN at 8K**; UD prefill −8.9 % | Fast, but numerically wrong |
| FP16 GR intermediates (UD) | Saves bytes | `q4_gr_norm_v4` already runs at 251 GB/s of a 320 GB/s peak — UD GR is close to the GDDR6 bandwidth wall, ceiling ≈ 1 %; UD `up` is Q6_K, converting to Q8_0 is not lossless | Dropped |
| VMM batch remap (547 tiles at the end of prefill) | Saves ~48.5 ms / run | `zeroing VRAM: invalid argument` at the end of loading on both lines | Reverted, root cause not investigated |
| KV ring 131072 as default | Faster 32K decode | IQ3 2K decode −25 %; fails the strict gate (meanKLD 0.12 – 0.13, Top-1 0.78) | Optional only |

**Known open issue:** IQ3 + MTP narrow ring crashes on the first wrap during decode (see `STRATA_MTP_KV_WINDOW=0` in §3.3).

## Upstream & Credits

shale-t4 is a fork of [`2954-ly/shale`](https://github.com/2954-ly/shale) **v0.8.0** (branch `t4-prefill-opt`), which is itself built on
[PolyStrata](https://github.com/simplexai-labs/PolyStrata) and [Strata](https://github.com/Niko1221/Strata). The upstream READMEs are archived
verbatim — that is the documentation for multi-card and 22 GB setups:

- [docs/upstream/shale-v0.8-README.md](docs/upstream/shale-v0.8-README.md) — upstream English README (v0.8.0)
- [docs/upstream/shale-v0.8-README_ZH.md](docs/upstream/shale-v0.8-README_ZH.md) — upstream Chinese README (v0.8.0)
- [docs/upstream/polystrata-README.zh-CN.md](docs/upstream/polystrata-README.zh-CN.md) — older Simplified Chinese README inherited from upstream
- Everything else under [`docs/`](docs/README.md), [`presets/`](presets/README.md), [`benchmarks/`](benchmarks/) is upstream material for other GPUs

| Project | Used for | License |
|---|---|---|
| [`2954-ly/shale`](https://github.com/2954-ly/shale) | Upstream engine (v0.8.0) | **MIT** — root [`LICENSE`](LICENSE), upstream copyright notice kept unchanged |
| [PolyStrata](https://github.com/simplexai-labs/PolyStrata) / [Strata](https://github.com/Niko1221/Strata) | Shale's own upstream | see upstream repositories |
| ISTA-DASLab · GSQ-RCO | IQ3_XXS quantisation and model | see model card |
| Unsloth · UD-IQ4_XS | UD quantisation and model | see model card |
| [`Zagitta/gpu-unlock`](https://github.com/Zagitta/gpu-unlock) | T4G Tensor Core unlock; the patch here derives from it | **GPL-2.0-only**, confined to `extras/t4g-gpu-unlock/` |
| `RadixArk/Qwen4-35B-A3B-Dflash2` | Optional draft model | see model card |

**Licensing in one line:** the engine code is **MIT**; the directory `extras/t4g-gpu-unlock/` is a **separate GPL-2.0-only**
patch — it is not linked by, or referenced from, the engine code.
