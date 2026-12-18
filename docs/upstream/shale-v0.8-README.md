> **Archived upstream document.** This is the original README of the upstream project (dual RTX 2080 Ti 22GB content), **not** how to use this repository. For Tesla T4 / T4G 16 GB see the [shale-t4 README](../../README.md). Kept verbatim for credit and reference; relative links inside are resolved from the repository root. Chinese original: [shale-v0.8-README_ZH.md](shale-v0.8-README_ZH.md).

> **Archived upstream document.** This is the original README of the upstream project (dual RTX 2080 Ti 22GB content), **not** how to use this repository. For Tesla T4 / T4G 16 GB see the [shale-t4 README](../../README.md). Kept verbatim for credit and reference; relative links inside are resolved from the repository root. Chinese original: [shale-v0.8-README_ZH.md](shale-v0.8-README_ZH.md).

# Shale (v0.8)

**High-efficiency LLM inference engine pushing legacy & budget NVIDIA GPUs to their silicon limits — engineered at the register & SASS level for NVIDIA Turing (`sm_75`), now scaling cleanly across Dual-GPU NVLink Tensor Parallelism (`--tp 2`).**

> **Upstream Attribution & License**: **Shale** is a downstream fork of **[PolyStrata](https://github.com/simplexai-labs/PolyStrata)** (by VecSzn and the PolyStrata contributors) and **[Strata](https://github.com/Niko1221/Strata)** (by Niko1221 and the Strata contributors). Full upstream Git commit history and the original MIT [`LICENSE`](./LICENSE) are preserved intact.

[中文文档 (`README_ZH.md`)](./README_ZH.md) · [Hardware Presets (`presets/`)](./presets/README.md) · [80K Bilingual-Balanced Draft Vocab Builder (`tools/build_draft_vocab.py`)](./tools/build_draft_vocab.py) · [Reproducible Quality & Profiling Benchmarks (`benchmarks/shale_v02/`)](./benchmarks/shale_v02/README.md) · [TU102 `IMMA.8832.S4` Experiment (`experiments/turing_int4_tc/`)](./experiments/turing_int4_tc/README.md)

---

## Headline Results — Dual RTX 2080 Ti 22GB NVLink TP=2 (`sm_75`, Stock 250W PL) · `Qwen4-35B-A3B` (`Q4_K_M`)

- **Hardware**: **2× Modded NVIDIA RTX 2080 Ti 22GB** (`44 GiB` total VRAM, `TU102` Turing `sm_75`, **NVLink NV2 P2P**, **stock clocks & stock 250W power limit** — zero overclocking).
- **Model & Footprint**: `Qwen4-35B-A3B` **`v4-Standard-Mixed-Q4_K_M`** + external 39G BF16 PLE + **`DFlash2-Q4` (`W=8`)** or **`MTP-1207` (`W=16`)** + `80,512` bilingual draft vocab. All **`10,240 / 10,240` routed experts 100% VRAM-resident** (`7.8 GiB/card`), **True `1M` (`1,048,576`) full-VRAM `q8_0` KV cache** (`19.4–20.4 GiB/card`, `58–61°C`, `0` CPU spill), plus co-resident CUDA `sm_75` **`strata-vision --gpu`** (`819 MiB` VRAM, `0.4 s` load).

| Workload (`Shale v0.8`, 2× RTX 2080 Ti 22GB NVLink TP=2, Stock 250W) | Mode / Setting | Measured Throughput / Result |
| :--- | :---: | :--- |
| **16K Cold Prefill Breakthrough** | `IQ3_XXS Bare` / `Q4_K_M Bare` | **`10,007.3 tok/s`** (`IQ3`) · **`9,800.8 tok/s`** (`Q4_K_M`) |
| **Peak Code Decode (`CODE16K_T0`)** | `Q4_K_M` + `MTP W=16`, `T=0` | **`929.9–973.4 tok/s`** (`100%` bit-exact `SHA16=a048525e58ee3635` vs `--tp 1`) |
| **All-Round 13-Task Suite (`df2_full13`)** | `Q4_K_M` + `DFlash2-Q4 (W=8)` | **`443.7 tok/s` mean** (`378.2` agg) · 6-task core **`467.7 tok/s`** (`CF128 420.1`, `ZH 336.8`) |
| **20-Task IQ Quality Benchmark (`IQ20`)** | `MTP W=16` / `DFlash2-Q4` | **`19 / 20 PASS`** (`MTP W=16`, `0` anomalies) · **`18 / 20 PASS`** (`DFlash2-Q4`, `434.8` agg) |
| **True `1M` Full-VRAM `q8_0` (`1,048,192` tok)** | `DFlash2-Q4 (W=8)` · `Phase 6F` | Cold PF **`6,156.3 tok/s`** (`170.26 s`) · Decode **`268.8 tok/s`** (`20.0/19.4 GiB`, `58–61°C`) |
| **True `1M` Full-VRAM `q8_0` (`1,048,192` tok)** | `MTP (W=16)` · `Phase 6F` | Cold PF **`6,058.0 tok/s`** (`173.03 s`) · Decode **`226.1 tok/s`** (`20.4/20.3 GiB`, `58–61°C`) |
| **GPU Vision Co-Residency (`1M` + `Q4_K_M`)** | `strata-vision --gpu` (`mmproj Q8_0`) | `0.4 s` GPU load (`819 MiB`), **`20.7 / 19.0 GiB`** total VRAM (`38–40°C`) |
| **Single-Card `--tp 1` Parity & Zero-Spill** | `cuobjdump` / `CODE16K_T0` | **`0` spill across all kernels**, **`0%` `--tp 1` regression**, bit-exact parity |

### Dual-GPU `16K → 1M` Full-VRAM Scaling Curve (`Shale v0.8`, `Q4_K_M`, Warmed Single-Process Cold PF)

| Context (`q8_0` Full-VRAM) | `DFlash2-Q4 (W=8)` PF (`tok/s`) | `DFlash2-Q4 (W=8)` DEC (`tok/s`) | `MTP (W=16)` PF (`tok/s`) | `MTP (W=16)` DEC (`tok/s`) | VRAM / Temp (`GPU0 / GPU1`) |
| :--- | ---: | ---: | ---: | ---: | :---: |
| `16K` (`16,000`) | `8,984.7` (`1.78 s`) | `335.6` | `8,923.1` (`1.79 s`) | `435.7` | `19.8 / 19.2 GiB` · `38–50°C` |
| `64K` (`65,152`) | `8,975.1` (`7.26 s`) | `308.8` | `8,702.1` (`7.49 s`) | `353.6` | `19.8 / 19.2 GiB` · `43–53°C` |
| `128K` (`130,688`) | `8,642.6` (`15.12 s`) | `285.7` | `8,389.7` (`15.58 s`) | `373.9` | `19.9 / 19.3 GiB` · `50–58°C` |
| `256K` (`261,760`) | `8,073.8` (`32.42 s`) | **`340.1`** | `7,856.0` (`33.32 s`) | `295.3` | `19.9 / 19.3 GiB` · `56–61°C` |
| `512K` (`523,904`) | `7,303.8` (`71.73 s`) | `229.3` | `7,152.5` (`73.25 s`) | `214.6` | `20.0 / 19.4 GiB` · `58–61°C` |
| **`1M` (`1,048,192`)** | **`6,156.3` (`170.26 s`)** | **`268.8`** | **`6,058.0` (`173.03 s`)** | **`226.1`** | **`20.0 / 19.4 GiB` · `58–61°C`** |

---

## Single-Card Reference — Single Modded RTX 2080 Ti 22GB (`sm_75`, 320W) · `Shale v0.6`

- **Hardware**: Single modded **NVIDIA RTX 2080 Ti 22GB** (`TU102`, Turing `sm_75`, 68 SMs, 352-bit GDDR6 **616 GB/s** @ 7400 MHz MEM / +90 MHz GR sweet spot, 320W TDP, 64 KiB max dynamic SMEM, no `cp.async`, no native BF16/FP8) + Intel Xeon E5-2698B v3 (2014 Haswell-EP) + 128 GB DDR3 + PCIe 3.0.
- **Model & Memory Footprint**: `Qwen4-35B-A3B` (`SC117` weight-level abliterated **`GSQ-RCO IQ3_XXS`**, 40 Trunk layers [30 GDN + 10 QSA] + 1 MTP layer `qwen4-mtp-1207.gguf` + `80,512`-row wave-aligned bilingual draft vocab `qwen4-draft-80512-bilingual.bin`), **`10,496 / 10,496` experts 100% VRAM-resident** (`11.8 GiB`, `0` CPU spill), **`256K` pure VRAM hot ring (`--kv-resident 262144`) + `512K` UVA hybrid ring (`--max-context 524288`)**, steady peak **`~21.0–21.3 GiB`** VRAM.

| Workload (`Shale v0.6`, single RTX 2080 Ti 22GB, 320W) | Setting | Measured Throughput / Result |
| :--- | :---: | :--- |
| **16K Cold Prefill (`code16k`)** | `cached=0`, 16,384 tok | **`5,950.0 tok/s`** mean (`5,952.2` med) · **`5,954.6 tok/s` peak** (**`~2.75 s`**) |
| **Chinese Long Writing (`ZH_2048`)** | `T=0.7, top_p=0.9` | **`266.09 tok/s`** mean · **`288.63 tok/s` peak** (`10.88–11.44 ms/r`) |
| **Code Implementation (`CODE_IMPL`)** | `T=0.7, top_p=0.9` | **`335.18 tok/s`** mean · **`345.18 tok/s` peak** (`12.58–13.01 ms/r`) |
| **4K Code Continuation (`CODE_4K`)** | `T=0.7, top_p=0.9` | **`440.43 tok/s`** mean · **`528.60 tok/s` peak** (`98.7%` draft acc) |
| **16K Code Continuation (`CODE_16K`)** | `T=0`, 16K ctx | **`549.52 tok/s`** mean · **`583.81 tok/s` peak** (`8.00 tok/r`, `13.70 ms/r`) |
| **Code Refactoring (`CODE_EDIT`)** | `T=0` / `T=0.7`, 1.6K ctx | **`540.18`** (`574.38` peak) @ `T=0` · **`521.56`** (`540.08` peak) @ `T=0.7` |
| **510K Hybrid Cold-RAM Context (`498.0K`)** | `256K` VRAM + `512K` UVA, `T=0.7` | Cold Prefill **`3,987.8 tok/s`** (`127.88 s`) · Decode **`188.04 tok/s`** (`21,277 MiB` VRAM) |
| **Multi-Concurrency Throughput (`--batch 8`)** | `B=8`, `8K` ctx, `T=0.3` math | Aggregate **`413.43 tok/s`** (**`3.29×`** vs `B=1`), E2E **`373.83 tok/s`**, **`8/8` math exact** (`18,010 MiB`) |
| **Anti-Truncation Serve Floor (`min_max_tokens=32768`)** | Client sends `max_tokens=4096` | Auto-raised to `32,768`; complete **`9,335–9,783` tok** HTML5 apps (`270.2–314.6 tok/s`, `finish=stop`) |

### Full Long-Context Scaling Curve (`16K → 510K`, Continuous Cold Prefill + `T=0.7` Decode)

| Context Length | KV Tier | Cold Prefill (`tok/s`) | Prefill Time | `T=0.7` Decode (`tok/s`) | Peak VRAM |
| :--- | :---: | ---: | ---: | ---: | ---: |
| `16.0K` (`16,384`) | `HOT_VRAM` | `5,495.0` | `2.98 s` | `262.19` | `21,136 MiB` |
| `64.0K` (`65,536`) | `HOT_VRAM` | `5,326.9` | `12.30 s` | `307.47` | `21,197 MiB` |
| `128.0K` (`131,072`) | `HOT_VRAM` | `5,021.1` | `26.10 s` | `289.59` | `21,281 MiB` |
| `192.0K` (`196,608`) | `HOT_VRAM` | `4,856.5` | `40.48 s` | `211.41` | `21,244 MiB` |
| `256.0K` (`262,144`) | `HOT_VRAM` | `4,660.1` | `56.25 s` | `209.90` | `21,276 MiB` |
| `384.0K` (`393,216`) | `HYBRID_COLD_RAM` | `4,281.5` | `91.84 s` | `189.00` | `21,262 MiB` |
| `498.0K` (`509,952`) | `HYBRID_COLD_RAM` | **`3,987.8`** | `127.88 s` | **`188.04`** | `21,277 MiB` |

### Multi-Concurrency Sweep (`--batch B --max-context 8192`, `T=0.3` Math)

| Batch `B` | Aggregate Decode (`tok/s`) | Speedup vs `B=1` | Per-Slot (`tok/s`) | E2E incl. Prefill (`tok/s`) | Peak VRAM |
| :---: | ---: | :---: | ---: | ---: | ---: |
| `1` | `125.65` | `1.00×` | `125.65` | `122.50` | `16,567 MiB` |
| `2` | `169.42` | `1.35×` | `84.71` | `161.96` | `16,783 MiB` |
| `3` | `256.82` | `2.04×` | `85.61` | `243.37` | `16,988 MiB` |
| `4` | `317.46` | `2.53×` | `79.37` | `297.85` | `17,181 MiB` |
| `5` | `350.04` | `2.79×` | `70.01` | `325.91` | `17,415 MiB` |
| `6` | `375.12` | `2.99×` | `62.52` | `347.30` | `17,604 MiB` |
| **`8`** | **`413.43`** | **`3.29×`** | **`51.68`** | **`373.83`** | **`18,010 MiB`** |

### Why `GSQ-RCO IQ3_XXS` Retains ~100% BF16 Quality (Not Uniform Lossy 3-Bit)
Seeing `IQ3` in the filename often triggers skepticism about severe accuracy loss. This production stack runs ISTA-DASLab's **non-uniform mixed-precision `GSQ-RCO` allocation (`3.25 bpw` across 911 tensors)** combined with **SC117 surgical weight-level abliteration**:
- **100% BF16 / F32**: `token_embd` (`1.02 GB`), the 20.5B N-gram table (`40.96 GB`), and all norms/routers (`413` tensors) remain untouched at native precision.
- **`Q8_0` (`280` tensors) & `Q6_K / Q5_K / Q4_K` (`78` tensors)**: Shared experts, GR attention projections, and the LM Head (`output.weight: Q6_K`) stay at high precision; Gumbel-Softmax optimized codebooks (`IQ3/IQ2`) compress only the redundant 256-way routed MoE experts.
- **Verified Fidelity + Zero Refusal**: Official ISTA-DASLab benchmark average is **`76.08` vs `75.91` native BF16 (`100.2%` retention)**; `Shale v0.6` against unmodified upstream `strata-poly` passes `63K` real long-session KLD at **`Top-1 = 64/64 (100.00%)`** (`meanKLD = 7.421e-04`) and `352K` cross-256K 3-needle NIAH at `100%` recall.

### Important Notice: Model Quantization & Preventing Reasoning Loops / CoT Collapse

> **Please read before deploying**: Most community reports of **repetitive thinking loops, chain-of-thought (CoT) collapse, or empty/truncated answers** are caused by mismatched ultra-low-bit quantizations or client-side sampling/token limits rather than kernel drift.

1. **Use the same quantized model whenever possible (`GSQ-RCO IQ3_XXS`)**:
   - Not all `IQ3_XXS` GGUFs are equal. Different quantization recipes assign wildly different bitwidths to attention, norms, shared experts, and the LM head.
   - Our verified stability and speed benchmarks use **ISTA-DASLab's `GSQ-RCO IQ3_XXS` (`3.25 bpw`, non-uniform mixed precision)** (specifically the `SC117` abliterated build). Other aggressive `IQ3_XXS` builds (such as standard/dynamic `UD-IQ3_XXS` variants with heavier compression on sensitive tensors) are noticeably more prone to CoT repetition and reasoning collapse on long multi-turn tasks.
   - If you cannot use `GSQ-RCO IQ3_XXS`, prefer a higher-precision quant (such as `Q4_K_M` / `UD-Q4_K_XL` if VRAM permits) rather than an arbitrary `IQ3_XXS` file.
2. **Built-in Anti-Loop & CoT Collapse Mitigations (`v0.6` Recommended Config)**:
   - **Avoid greedy decoding (`T=0`) for daily/long reasoning**: Always use non-greedy sampling (`"temperature": 0.7`, `"top_p": 0.9`). Greedy decoding (`T=0`) on long context or multi-turn agent loops easily enters degenerate repetition.
   - **Enable `"reasoning_loop_recovery": "recover"`** in server JSON (pre-enabled in [`presets/rtx2080ti-22gb-mod.json`](./presets/rtx2080ti-22gb-mod.json)): If a reasoning chain ever falls into a repetitive loop, `serve.server` automatically detects it, closes the stuck `<think>` block, and recovers cleanly into the final answer.
   - **Avoid high default `presence_penalty`**: We tested `presence_penalty=0.6` and intentionally removed it from the default preset because it degrades complex coding/3D geometry accuracy; only apply a mild penalty (e.g., `0.2–0.4`, accelerated by `STRATA_GPU_PENALTY_V05=1`) if an alternative quant still loops.
   - **Prevent silent 4K/8K client truncation**: Keep `"answer_room": false` and `"min_max_tokens": 32768` in server config so frontends sending small default `max_tokens` (e.g., `4096`/`8192`) do not cut off the model mid-`<think>` and produce empty answers.
   - **Engine-level fixes included in `v0.6`**: Fixed the `gpu_sample` `top_k=0` flat fallback edge case and `Engine::load_state()` async sync reset, eliminating sampling-path anomalies across long sessions.
3. **GPU Vision Tower (`"vision": { "gpu": true }`) — Dual-GPU v0.8 Supported vs Single-Card 22GB Caution**:
   - **Dual-GPU 44GB (`--tp 2`, `v0.8`)**: Fully verified! Build `strata-vision` with `-DSTRATA_VISION_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75-real` (`terminal/tools/vision`), set `--vram-reserve-mib 1536`, and enable `"vision": { "gpu": true }` (`819 MiB` VRAM, `0.4 s` GPU load alongside `1M` full-VRAM `Q4_K_M` + `DFlash2-Q4`).
   - **Single-Card 22GB**: Keep `"vision": { "gpu": false }` (CPU vision encoder) when running a `256K` hot ring + 100% resident experts to avoid OOM.

---

## Version Evolution (`v0.1` → `v0.8`)

> **Benchmark Discipline**: `v0.1`–`v0.3.1` progression was measured on frozen `Qwen4-35B-A3B` (`IQ3_S`) cleanly separating Pure-SW vs `+1207 MTP`. From `v0.3.3`–`v0.6`, universal `5×5` persistent `IQ2/IQ3` MoE runs `SC117` abliterated `GSQ-RCO IQ3_XXS` + `1207 MTP` with all `10,496/10,496` experts 100% VRAM-resident (`256K` pure VRAM hot ring + `512K` UVA hybrid ring + `80,512` bilingual draft vocab in `v0.6`).

| Release / Tag | Key Turing (`sm_75`) Architectural Breakthroughs | Verified Highlights |
| :--- | :--- | :--- |
| **`v0.1`** (`shale-v0.1-frozen`, C8–C13) | `sm_75` FP16 GDN Tensor Core (`2.95×`), Whole-Trunk 40-layer Decode CUDA Graph, bank-free 128-th `m8n8k16` INT8 TC dense/GR & `IQ3_S` MoE, 0-ULP Split-3/3 pruned LM Head (`T=0`). | Pure SW `299.1 tok/s` (`+MTP` `326.5 / 338.5 tok/s` `cf128`); `19.23 GiB` VRAM. |
| **`v0.2`** (`v0.2.0`, C14–C15) | Turing 64 KiB SMEM compaction (`+640 B` fix unlocking `NJ=8 / 512 th` for `Q4_K/Q5_K` prefill), decode glue fusion (`route_and_group`, `q4_gr_norm_v4`, `combine_v4`), `float4` vectorization. | 16K prefill **`2,543.9 tok/s`**; `cf128` Pure SW **`301.0`** / `+MTP` **`342.8 tok/s`**; `19.19–19.21 GiB`. |
| **`v0.3`** (`shale-v0.3-release`, `76f086807`) | Tile-Local SoA + `S=8` Persistent MoE Megakernel (`Arch 1+2`); `sm_75` INT8-TC Flash-Decode & FP16-TC FlashAttention (`Arch 4/4B`); 1-Step MTP CUDA Graph & adaptive window (`Arch 3`); `0 B`-padding Dense/`Q8_0` Dual-Plane SoA + full-vocab GPU `T>0` sampling (`Arch 5`). | 16K prefill **`2,891.8 tok/s`**; `cf128` **`403.3 tok/s`** (`+MTP`); `D2H` cut **`-99.69%`** (`320.8 → 0.99 MB`); `18.40 GiB` VRAM. |
| **`v0.3.1`–`v0.3.5`** (`v0.3.5`, `db36253f1`) | **512K UVA hybrid hot/cold ring QSA** (`STRATA_UVA_QSA=1`), **universal `5×5` persistent `IQ2/IQ3` MoE (`39/40` layers)**, **`99.61%` Verify-Tail CUDA Graph**, **100% lossless GPU Leviathan spec-reject**, **`Q6_K IMMA.8816` all-M**, **Turing `MATCH.ANY` Split-N QSA Indexer (`2.09×`)**, and **`131,072` EN+ZH bilingual draft vocab**. | 16K prefill **`2,819.5 tok/s`**; live 3D pelican **`240.1 tok/s`**; `code16k` **`466.9 tok/s`**; `128K` hot ring + `512K` UVA in **`18.85 GiB`**. |
| **`v0.4`** (`shale-v0.4-m15-hotfix-release`, `M1–M15`) | **End-to-end Turing FP16 Tensor Core prefill pipeline (`0 B` extra VRAM)**: QSA Union bitmap (`M1`), zero-spill `i8m_k128` + `IQ1_M (T=29)` (`M2/M12`), 2-CTA single-plane FP16TC GDN (`M3/M13`), full-rate FP16TC Dense K-Quant/`Q8_0`/BF16 (`M7/M10`), FP16TC QSA indexer (`M9`, `4.65×`), MoE 128-bit dead-SMEM FP16 epilogue + Dual-KV `Bc=16` (`M14`), GDN `qkv_`/B.wo FP16 direct + half-size FP16 Embed H2D (`M15`). | 16K cold prefill **`2,808 → 5,571.7 med / 5,941.6 peak tok/s`** (**`2.00×–2.11×`**), `0.0%` M=1 decode regression, `0 B` extra VRAM. |
| **`v0.5`** (`v0.5.0`, `D1–D6-D` + `81a234f42`) | **Six-stage Turing decode & penalty overhaul**: Dense SoA & BF16 Router Split-K (`D1`), fused GR down TC & SharedExp SwiGLU+Q8_1 (`D2`), **zero-snapshot GDN ping-pong banks** (`D3`), single-graph bank swap + Layer-0 PLE overlap + spin sync (`D4`), SMEM bitmask `route_and_group_lpt` (`D5`), fused K+V UVA store + 68-SM `fdec` Split-KV (`D6-B`), **zero-spill full-GPU sliding-window penalty kernel + Tail Graph Mode 4 (`D6-D`)**. | 4K `T=0.7` code **`534.1 tok/s`**; 16K code **`505.8–511.1 tok/s`**; penalized ZH **`250.64 tok/s` (`+18.1%`)**; 40-turn 3D pelican **`245.93 tok/s`** avg (peak **`315.3`**). |
| **`v0.6`** (`v0.6.0`, `STRATA_*_V06`) | **512K long-context & decode-bubble breakthrough**: 2-pass `float4`+`MATCH.ANY` QSA Top-K & L2 multi-T FP16 TC QSA Score (`STRATA_PF_LONGCTX_V06`), SM-aware persistent MoE CTA scheduling (`STRATA_MOE_CTA_V06`), **coalesced 2KB/block UVA cold-KV prefill staging (`STRATA_PF_512K_V06`, `+34.5%` 510K PF)**, **`0 B`-extra-VRAM per-layer GPU cold-block cache & 15-bit QSA Top-K (`STRATA_DEC_512K_V06`)**, **`80,512` wave-aligned bilingual draft vocab + `O(1)`/Top-64 `spec_finalize` (`A-1`, `-34.6%` Draft Head, `-84 MiB` VRAM)**, graph recapture & RAM poll elimination (`A-2a`), low-reg Split-K & `uint4` 4-row BF16 GEMV (`A-3a`), `Engine::load_state()` sync fix, `gpu_sample` `top_k=0` fallback, and **`server.py` `min_max_tokens` anti-truncation floor**. | 16K PF **`5,954.6 tok/s`**; `ZH_2048` **`266.1` (`288.6` peak)**; `CODE_16K` **`549.5` (`583.8` peak)**; `510K` PF **`3,987.8`** / DEC **`188.0 tok/s`**; `B=8` **`413.4 tok/s` (`3.29×`)**; `256K` VRAM hot ring + `512K` UVA. |
| **`v0.8`** (`v0.8.0`, `08f81ff09` + `a97400797`) | **Dual-GPU NVLink TP=2 (`--tp 2`) & Full-VRAM `1M` Q4_K_M Overhaul (100% 0-spill)**: Lock-free P2P NVLink runtime (`tp2_runtime.{hpp,cu}`), zero-dequant GGML weight sharding (`tp2_weight_slice.hpp`), 0-SM Copy-Engine async NVLink 3-way overlap, TP=2 persistent FP16 weight cache + `PB=4096` prefill, 8/8 0-spill `fattn_q8` HMMA, dual-GPU async `behind_states`, Load-Time Dual-Plane `Q8_0` SoA GR, 128-slot LPT persistent MoE (`W=1..16`), `Q6_K m8_4w` + `bfly Q8 IMMA M5..16` + `uint4 BF16 M16` + TP=2 `DFlash2-Q4` & `D-cut` (`0.03`), plus `serve.server` read-only loop-guard & duplicate tool-call suppression (`a97400797`) and CUDA `sm_75` GPU `strata-vision` co-residency. | **16K PF `10,007.3` (`IQ3`) / `9,800.8` (`Q4`)**; **Peak Code `929.9–973.4 tok/s` (`W=16`)**; **13-task mean `443.7` (core `467.7`)**; **True `1M` full-VRAM `q8_0` `6,156.3 PF / 268.8 DEC`**; **`19/20` IQ20 PASS**; `--tp 1` zero regression. |

### Why the `80,512` Bilingual-Balanced Draft Vocabulary (`v0.6 A-1`) Matters
In `Qwen4-35B-A3B`'s 248,320-token vocabulary, IDs `[0..95k)` cover English/code/bytes while core Chinese multi-character tokens reside in `[95k..152k)`. `v0.3.5` fixed the `-26.4 tok/s` Chinese truncation penalty with a `131,072`-row vocabulary; `v0.6` introduces `--mode bilingual-balanced --wave-align 2176` (`68 SMs × 32 rows`), shrinking the draft head to **`80,512` rows** (`qwen4-draft-80512-bilingual.bin`) while preserving bytes, control tokens, UTF-8 partials, Markdown/math symbols, and high-frequency EN+ZH+Code tokens — **saving `84 MiB` VRAM** and cutting Draft Head latency by **`-34.6%`** (`191.0 → 124.9 µs/step`) with zero acceptance loss.

---

## Verification, Quality & Zero-Spill Audit (100% PASS)

| Audit Dimension | Protocol & Scope | Verified Result | Verdict |
| :--- | :--- | :--- | :---: |
| **SASS Zero-Spill Audit** | `cuobjdump -res-usage` & `-sass` across every `v0.1`–`v0.6` Shale CUDA kernel (incl. `q4_qsa_dec_cache_lookup`, `dhq4_split22_spec_finalize`, `gemv_bf16_v06`, `q4_qsa_cold_*`) | **`STACK == 0 && LOCAL == 0 && LDL == 0 && STL == 0`** (`0` violations across all kernels) | **PASS** |
| **`v0.6` vs Official Upstream `8K+256` KLD** | Full `v0.6` stack vs unmodified upstream `engine-poly/strata-poly` (8,192 prompt + 256 steps) | `PPL 1.85182 → 1.85288` (**`ΔPPL = +0.0571%`**), **`Top-1 = 248 / 256 (96.88%)`**, `meanKLD = 8.265e-03` | **PASS** |
| **`v0.6` `63K` Real Long-Session KLD** | Real 63K multi-turn agent trace (`session-db2ee014`, 6 incremental turns with images) vs official upstream | **`Top-1 = 64 / 64 (100.00%)`**, **`meanKLD = 7.421e-04`**, `PPL 1.20944 → 1.20291` (`-0.54%`), 6-turn replay **`0-ULP` exact** | **PASS** |
| **`352K` Cross-256K 3-Needle NIAH** | `351,661`-token context spanning cold RAM (~17K, ~168K) & hot VRAM (~334K) needles + arithmetic sum | **`3 / 3` (100%) exact recall**, sum **`18,367,100`** exact, decode **`220.6 tok/s`**, `0` loops | **PASS** |
| **Anti-Truncation & Boundary Tests** | `server.py` `min_max_tokens=32768`: client sends `max_tokens=4096` (HTML5 apps) & `max_tokens=64` (`<256` probe) | `4096 → 32768` auto-raised, **`9,335–9,783` tok** complete (`finish=stop`, `270–315 tok/s`); `64` probe untouched (`finish=length`) | **PASS** |
| **Multi-Concurrency `B=8` Math Accuracy** | `--batch 8 --max-context 8192`, `T=0.3` concurrent math suite | Aggregate **`413.43 tok/s` (`3.29×`)**, **`8 / 8` (100%) exact math**, `18,010 MiB` peak VRAM | **PASS** |

---

## Quick Build, 80K Bilingual Draft Vocab & Run (`sm_75` Turing)

### 1. Build (`sm_75` Engine + CUDA GPU Vision Tower)
```bash
# Main TP=1 / TP=2 inference engine
cmake -S engine -B build-shale-sm75 -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES="75-real" \
  -DSTRATA_GEOMETRY=flash_next \
  -DSTRATA_ENABLE_CUDA=ON
cmake --build build-shale-sm75 --target strata-poly -j $(nproc)

# CUDA sm_75 GPU vision tower (co-resident with Dual-GPU 44GB TP=2 + 1M KV; ~819 MiB VRAM)
cmake -S terminal/tools/vision -B build-vision -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_VISION_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES="75-real"
cmake --build build-vision --target strata-vision -j $(nproc)
```

### 2. Generate the `80,512` Wave-Aligned Bilingual Draft Vocabulary (`qwen4-draft-80512-bilingual.bin`)
```bash
python3 tools/build_draft_vocab.py \
  --k 80512 \
  --mode bilingual-balanced \
  --wave-align 2176 \
  --tokenizer /path/to/qwen4/tokenizer \
  --out /path/to/qwen4-draft-80512-bilingual.bin
```
> Pass additional domain text directories via `--corpus /path/to/docs /path/to/code` if desired, or omit `--draft-vocab-file` and pass `--draft-vocab 151552` to use the built-in `[0..151,552)` EN+ZH prefix directly.

### 3. Run (Dual-GPU 2× RTX 2080 Ti 22GB NVLink `v0.8` or Single-Card `v0.6`)
```bash
# Dual-GPU NVLink TP=2 (Qwen4-35B-A3B Q4_K_M + True 1M Full-VRAM + DFlash2-Q4 + GPU Vision)
export SHALE_BIN=./build-shale-sm75/strata-poly
export MODEL_PATH=/path/to/Qwen4-35B-A3B-v4-Standard-Mixed-Q4_K_M.gguf
export PLE_GGUF=/path/to/Qwen4-35B-A3B-PLE-00002-of-00002.gguf
export DFLASH2_DIR=/path/to/dflash2
export DRAFT_VOCAB=/path/to/qwen4-draft-80512-bilingual.bin
./presets/rtx2080ti-22gb-tp2-nvlink.sh --prompt "Write a CUDA kernel for warp-level reduction." --max-new 256

# Server mode with GPU vision enabled (vision.gpu=true, 1M context, reasoning_budget_tokens=32768)
PYTHONPATH=terminal python3 -m serve.server --engine strata --config presets/rtx2080ti-22gb-tp2-nvlink.json
```
> Single modded 22GB card users can continue using `./presets/rtx2080ti-22gb-mod.sh` and `presets/rtx2080ti-22gb-mod.json` (`--tp 1`, zero regression).

See [`presets/README.md`](./presets/README.md) for **Modded RTX 2080 Ti 22GB** (hardware-verified `v0.6` config with `--kv-resident 262144` and `--max-context 524288`), **Tesla T4 16GB**, and **Stock RTX 2080 Ti 11GB** presets, plus the complete `v0.1`–`v0.6` environment-variable toggle matrix (`=0` cleanly reverts any individual feature).

---

## Credits & License

- Built on **[PolyStrata](https://github.com/simplexai-labs/PolyStrata)** and **[Strata](https://github.com/Niko1221/Strata)**, with quantization foundations from GGML.
- Released under the MIT License — see [`LICENSE`](./LICENSE).
