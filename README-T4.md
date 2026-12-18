# Shale-T4 — Shale v0.8 tuned for a single 16 GiB NVIDIA Tesla T4 / T4G

[中文](#中文) · [English](#english)

Fork of [`2954-ly/shale`](https://github.com/2954-ly/shale) v0.8.0 (MIT), branch `t4-prefill-opt`.
Model: **Qwen4-35B-A3B** (MoE, 40 layers, 10,240 routed experts) in **GSQ-RCO IQ3_XXS** or **UD-IQ4_XS**,
running entirely from a **16 GiB Turing `sm_75` card at a 70 W power limit**.

| | Prefill (2K → 32K ctx) | Decode (2K ctx) |
|---|---|---|
| **GSQ-RCO IQ3_XXS** | **1,783 – 1,938 tok/s**, 1,913 tok/s at 32K | **118 tok/s** (128.7 on JSON) |
| **UD-IQ4_XS** | **1,744 – 1,840 tok/s**, 1,779 tok/s at 32K | **61 tok/s** (72 with DFlash2 on code/JSON) |
| Upstream Strata 0.2.33, same card | 806–840 tok/s (page cache warm) | 17–27 tok/s |

Everything below was measured on real hardware; the numbers that do **not** hold up are listed too
([Rejected directions](#否决的方向--rejected-directions)).

---

## 中文

### 1. 核心成绩

硬件与口径：T4G 解锁态 16,384 MiB（ECC 关），70 W 功耗墙，NVMe 上的模型。新起进程、`--prompt-batch 2048`、
`--stage-ring 1`、无画像、不冻结专家、`--temperature 0`。读入 = 提示词处理速度；出字 = 生成速度，出字 128 个词元。
**出字速度与内容强相关**（草稿采纳率 17%–93% 都有），同配置各趟之间有 ±20% 跳动。

**读入（tok/s，`--kv-resident 65536`，冷读 = 新进程第一次读盘）**

| 线 | 2K | 4K | 8K | 16K | 32K |
|---|---|---|---|---|---|
| GSQ-RCO IQ3_XXS | 1783 | 1882 | 1924 | **1938** | **1913** |
| UD-IQ4_XS | 1744 | 1828 | 1840 | 1828 | 1779 |

原版 Strata 的对照是经 HTTP 测的，出字内容是英文思考、草稿关闭，口径不完全一样，只作量级参照；原版在**出厂锁定态 15 GiB** 上的数没能同尺子重测（解锁后不能再锁回去），没有列进来。

暖读（页缓存已热）与冷读相差 1% 以内：IQ3 2K 1778–1784、32K 1837–1903；UD 2K 1800–1808、32K 1714–1742。

**出字（tok/s，同上）**

| 线 | 2K | 8K | 16K | 32K |
|---|---|---|---|---|
| GSQ-RCO IQ3_XXS | 117（暖 118） | 79（暖 108） | 87 | 75（暖 77） |
| UD-IQ4_XS | 58（暖 61） | 50（暖 57） | 53（暖 54） | 56（暖 52–56） |

**`--kv-resident` 前后对比（读入 tok/s，8192 → 65536）**：16K 上 UD **400 → 1780**（+345%），IQ3 **409 → 1890**（+362%）；
32K 上 396/404 → 1725/1845；8K 出字 UD 44.1 → 57.3，IQ3 50.6 → 约 108。2K/4K 读入与 2K 出字不变。

**四个中文真实场景出字（tok/s，11 条提示词，出字 512，官方 chat 模板，`--kv-resident 131072`）**

| 线 | 创意写作 | 结构化 JSON / 表格 / YAML | 代码 | 多轮对话 | 11 条中位 |
|---|---|---|---|---|---|
| UD-IQ4_XS | 61.4 | 70.7 | 64.3 | 63.0 | 63.8 |
| GSQ-RCO IQ3_XXS | 74.8 | **113.3** | **115.7** | 100.1 | **106.4** |

**DFlash2 草稿模型（魔搭 `RadixArk/Qwen4-35B-A3B-Dflash2`）**

| 线 | 内置 MTP | DFlash2 | 创意写作 | 结构化 | 代码 | 多轮对话 |
|---|---|---|---|---|---|---|
| UD-IQ4_XS | 63.8 | **72.1（+13%）** | 61.4 → 60.9 | 70.7 → **86.4** | 64.3 → **80.0** | 63.0 → 67.7 |
| GSQ-RCO IQ3_XXS | **106.4** | 80.5（−24%） | 74.8 → 67.1 | 113.3 → 95.4 | 115.7 → 100.1 | 100.1 → 73.9 |

结论：**IQ3 线别换**（内置 MTP 更快）；**UD 线写代码 / JSON / 表格时换**（`DFLASH2=1`），散文聊天不用。DFlash2 占 660 MiB 显存，
UD 少驻留 500 个专家，读入不受影响（±2%）。猜测解码的输出由目标模型逐个校验，换草稿不改答案分布。

**零精度退化验证（teacher-forcing，冻结专家，`--kv-resident` 8192 → 65536）**

| 对比 | 位置数 | Top-1 一致 | meanKLD | ΔPPL |
|---|---|---|---|---|
| UD-IQ4_XS, mix2k | 1800 | **1.0000** | **0** | **0.000%** |
| GSQ-RCO IQ3_XXS, mix2k | 1800 | **1.0000** | **0** | **0.000%** |

65536 与 8192 走的是同一条环路径，只是环更长；不出环时逐位相同。16K/32K 上的提升全部来自「不再出环」。

### 2. 优化技术栈（分支 `t4-prefill-opt` 的 12 个提交）

| 方向 | 做法 | 结果 |
|---|---|---|
| **`FAST_PLE` + engram-Q8_0 行预取** | 加载模型时就把提示词对应的 PLE 行预取出来，再把预取藏到加载和上一个 call 后面（专用线程顶满 NVMe 队列深度） | 彻底消除 1–2.8 s 的 SSD 缺页停顿；冷启动与热启动差 1% 以内，结果逐位不变 |
| **`UVA QSA` 环回绕腐坏根修** | KV 环回绕之后 UVA QSA 的热/冷环路径会读到腐坏数据 | 治愈 IQ3 8K 崩溃与 UD 8K 静默错答 |
| **`--control-vector-scaled` 移植** | 投影模式、每层方向（`--cvec-mode project --cvec-dir per-layer`），整段进 CUDA Graph | 开销约 1%（速度 −1~2%）；默认不带，零开销 |
| **16 GiB 甜点配置** | `--kv-resident 65536` + `STRATA_MTP_KV_WINDOW=0` | 消除 16K 的 400 tok/s 悬崖；规避 IQ3 + MTP 窄环回绕崩溃 |
| **硬件双解锁** | `gpu-unlock` T4G 补丁（见 `extras/`）+ 关 ECC | Tensor Core 速率 14.9 → 41.2 TFLOPS；显存 15,360 → 16,384 MiB |
| MoE 可选开关（默认全关） | `--expert-profile-read-only`、`--tf-tail`、确定性/校验和插桩 | 默认构建数值与 v0.8 逐位一致 |

**专家驻留**：UD 6756 / 10240，IQ3 9632 / 10496（含 MTP 块）。其余专家按需从盘读入——这就是读入路径必须先解决停顿的原因。

**为什么是 65536 而不是 131072**：131072 在 32K 出字更快（UD 57.7 / IQ3 83.5，对 52.2 / 61），但 IQ3 的 2K 出字从 118 掉到 81–94
（5 趟一致，−25%），UD 2K 读入 −2.5%。日常对话几乎都在 4K 以内，所以定 65536。长文优先可以 `KV_RESIDENT=131072`，
但要清楚它**不是逐位等价**（走的是另一条路径，多驻留 139 / 199 个专家）。

### 否决的方向（给后来者避坑）

每一项都在同一块 16 GiB 卡上做了 ABAB 对照，**都没有合入**：

| 方向 | 看起来 | 实际 | 为什么否决 |
|---|---|---|---|
| 整层 SoA（IQ3，`STRATA_T4_SOA_LAYERS=1`） | 读入 +4.9%，出字 86 → 118 | meanKLD 0.215（2K）/ 0.321（4K），TF 困惑度 **+396% / +4883%**，Top-1 62% / 47%，8K 出 **NaN**；UD 读入 −8.9% | 快，但数值是错的 |
| k128 IQ AoS（`STRATA_PF_I8M_K128` bit 7） | 新增 30 个内核实例，STACK=0 LOCAL=0 | IQ3 4K 读入 1972 → 1900（**−3.6%**） | 负收益 |
| VMM 批量重映射（读入收尾 547 片） | 省约 48.5 ms/趟 | 加载末尾报 `zeroing VRAM: invalid argument`，两条线都跑不起来 | 撤回，根因没查清 |
| GR 走 FP16 中间激活（UD） | 省字节 | `q4_gr_norm_v4` 已跑到 251 GB/s（峰值 320），上限约 1%；UD 的 up 是 Q6_K，转 Q8_0 不无损 | 放弃 |
| `CUDA_MODULE_LOADING=EAGER` | 2K 读入 **+6.3 ~ 7.1%** | 显存少放约 155 个专家，专家落位变了，数值不逐位相同 | 做成可选 `EAGER=1`，默认关 |
| KV 环 131072 | 32K 出字更快 | IQ3 2K 出字 −25%；严格门禁不过（meanKLD 0.12–0.13，Top-1 0.78） | 不作默认 |

**70 W 功耗墙**：读入全程顶在 70 W，SM 主频 1290–1590 MHz 随内核耗电浮动——越「啰嗦」的内核越吃亏，张量核常常在等电。
所以在这块卡上，优化方向是**降指令数、降能耗**，而不是加并行度；再往上要靠更高功耗上限或更省电的内核，不是调参数。

**已知未解**：IQ3 + MTP 窄环在出字阶段第一次回绕必崩（`draft: an illegal memory access`），compute-sanitizer / cuda-gdb 下不复现，
根因没找到，目前用 `STRATA_MTP_KV_WINDOW=0` 规避。欢迎 PR。

### 3. 编译、部署与使用

#### 3.1 准备

- 一块 Tesla T4 / T4G 16 GiB（T4G 见 `extras/t4g-gpu-unlock/README.md`），Linux，CUDA 12.x / 13.x，CMake，Ninja，NVMe（强烈建议）
- 模型文件（不在本仓库）：
  - GSQ-RCO IQ3_XXS 主干 GGUF（两片）
  - UD-IQ4_XS 主干 GGUF + engram-Q8_0 PLE GGUF（`.gguf_file`）
  - 双语草稿词表 `qwen4-draft-80512-bilingual.bin`（可用上游 `tools/build_draft_vocab.py` 自建）
  - tokenizer 目录
- `terminal/serve/server.py` 的依赖：`jinja2 regex psutil numpy`（建议单独建一个 venv）

#### 3.2 编译

```sh
git clone -b t4-prefill-opt https://github.com/fangtang951210/shale-t4
cd shale-t4
bash scripts/t4/build-sm75.sh          # 产物 build-sm75/strata-poly，日志 build-sm75/build.log
```

#### 3.3 一键启服（Web UI + OpenAI 兼容 API）

```sh
export SHALE_DIR=$PWD
export SHALE_BIN=$PWD/build-sm75/strata-poly
export PYTHON=/path/to/venv/bin/python
export TOKENIZER=/path/to/models/tokenizer
export DRAFT_VOCAB=/path/to/models/qwen4-draft-80512-bilingual.bin
export STATE_DIR=/path/to/shale-state        # 运行配置、日志、pid 都落在这里

# GSQ-RCO IQ3_XXS（日常聊天 / 写代码，最快）
MODEL_PATH=/path/to/models/IQ3_XXS-00001-of-00002.gguf \
  ./scripts/t4/serve-iq3-xxs.sh start        # 前台；DAEMON=1 放后台；端口 8081

# UD-IQ4_XS（答案质量优先，要用控制向量选它）
MODEL_PATH=/path/to/models/trunk40-UD-IQ4_XS.gguf \
PLE_GGUF=/path/to/models/Qwen4-35B-A3B-engram-Q8_0.gguf_file \
  ./scripts/t4/serve-ud-iq4xs.sh start       # 端口 8080
```

其它子命令：`stop`（停服务并确认显存回到 0）· `status` · `restart` · `logs`。

| 变量 | 默认 | 说明 |
|---|---|---|
| `HOST` / `PORT` | `0.0.0.0` / `8081`（UD 为 8080） | 监听地址与端口；只给本机用就 `HOST=127.0.0.1` |
| `API_KEY` | 空 | 设了就要求 `Authorization: Bearer <key>`；绑 `0.0.0.0` 时建议设 |
| `CTX` | `131072` | 上下文长度 |
| `KV_RESIDENT` | `65536` | 显存常驻 KV 行数；长文优先可设 `131072`（见上） |
| `CVEC` | `0` | `1` = 去拒答投影控制向量，需给 `CVEC_PATH`；可选 `CVEC_SCALE`、`CVEC_LAYERS`（默认 `8,33`） |
| `PROFILE` | `0` | `1` = 用专家画像选常驻专家，需给 `PROFILE_PATH`；`PROFILE_RW=1` 允许回写 |
| `EAGER` | `0` | `1` = `CUDA_MODULE_LOADING=EAGER`，2K 读入 +6~7%，数值不逐位相同 |
| `DFLASH2` | `0`（仅 UD） | `1` = 换 DFlash2 草稿，`DFLASH2_DIR` 指向含 `model.safetensors` + `config.json` 的目录 |
| `MTP_SLIM` | `0`（仅 IQ3） | `1` = 恢复引擎默认 MTP 窄环（8K 上下文会崩，仅供调试） |
| `STAGE_RING` | `1` | `0` = 不带 `--stage-ring 1` |

#### 3.4 Web UI 与 API

启动后浏览器打开 `http://<YOUR_NAS_IP>:8081/`：原版 Web UI，监控面板在页面的 **Monitor** 里。

| 接口 | 说明 |
|---|---|
| `GET /health` · `GET /status` | 存活 / 已加载、当前状态 |
| `GET /metrics` · `/metrics/prometheus` | 遥测（引擎、请求、硬件） |
| `GET /v1/models` | 模型列表 |
| `POST /v1/chat/completions` | OpenAI 对话，支持 `stream: true`（SSE） |
| `POST /v1/messages` · `/v1/completions` · `/v1/responses` | Anthropic / 兼容接口 |

```sh
curl http://<YOUR_NAS_IP>:8081/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b-gsq-rco-iq3xxs-t4","messages":[{"role":"user","content":"用一句话介绍你自己"}],"max_tokens":200}'
```

响应带 `usage` 和 `timings`（读入 / 出字速度、草稿采纳数）。设了 `API_KEY` 时加 `-H "Authorization: Bearer <key>"`。

**确定性说明**：不冻结专家时，专家落位随使用变化，同配置两趟的贪心输出**可能不逐字相同**。这是引擎既有行为，不是本分支引入的。

### 4. 致谢与许可

| 项目 | 用到了什么 | 许可 |
|---|---|---|
| [`2954-ly/shale`](https://github.com/2954-ly/shale) | 上游引擎本体（v0.8.0），本仓库是它的 fork | MIT |
| [PolyStrata](https://github.com/simplexai-labs/PolyStrata) / Strata | shale 的上游 | 见上游仓库 |
| ISTA-DASLab · GSQ-RCO | IQ3_XXS 量化方法与模型 | 见模型卡 |
| Unsloth · UD-IQ4_XS | UD 量化方法与模型 | 见模型卡 |
| [`Zagitta/gpu-unlock`](https://github.com/Zagitta/gpu-unlock) | T4G Tensor Core 解锁，本仓库的 T4G 补丁基于它 | **GPL-2.0-only**，仅 `extras/t4g-gpu-unlock/` |
| 魔搭 `RadixArk/Qwen4-35B-A3B-Dflash2` | 可选草稿模型 | 见模型卡 |

- 引擎代码：**MIT**，根目录 `LICENSE` 原样保留上游版权声明。
- `extras/t4g-gpu-unlock/`：**GPL-2.0-only**，与主体清晰隔离，不链接、不被主体引用。

---

## English

### Highlights

Single Tesla T4G 16 GiB (Turing `sm_75`, Tensor Core unlock applied, ECC off → 16,384 MiB, 70 W power limit), NVMe,
Qwen4-35B-A3B, fresh process, `--prompt-batch 2048`, `--stage-ring 1`, greedy, 128 generated tokens.

| | Prefill 2K / 4K / 8K / 16K / 32K | Decode 2K / 8K / 16K / 32K |
|---|---|---|
| **GSQ-RCO IQ3_XXS** | 1783 / 1882 / 1924 / **1938** / **1913** tok/s | 117 / 79 / 87 / 75 tok/s |
| **UD-IQ4_XS** | 1744 / 1828 / 1840 / 1828 / 1779 tok/s | 58 / 50 / 53 / 56 tok/s |
| Upstream Strata 0.2.33, same card | 806–840 (page cache warm) | 17–27 |

The upstream Strata row was measured over HTTP with different content and drafting off — order-of-magnitude reference only.
Cold (first read from disk) and warm prefill are within 1%. `--kv-resident 65536` removes the 16K cliff:
prefill at 16K goes from 400 → 1780 (UD) and 409 → 1890 (IQ3) tok/s, **bit-identical on 2K**
(Top-1 agreement 1.0000, meanKLD 0, ΔPPL 0.000% over 1800 positions).

Chinese real-world decode (11 prompts, 512 tokens): IQ3 106.4 tok/s median (JSON 128.7, code 115.7);
UD 63.8. The DFlash2 draft model helps UD on code / JSON / tables (+13% median) and hurts IQ3 (−24%).

### What changed vs upstream (`t4-prefill-opt`, 12 commits)

- **`FAST_PLE` + engram-Q8_0 row prefetch** — hides the 1–2.8 s SSD page-fault stalls behind model load and the previous call.
- **`UVA QSA` wrap-around corruption fix** — cures the IQ3 8K crash and the UD 8K silently-wrong answers.
- **`--control-vector-scaled`** ported into the CUDA Graph (project mode, per-layer direction), ~1% cost, off by default.
- **16 GiB sweet spot** — `--kv-resident 65536` and `STRATA_MTP_KV_WINDOW=0` (IQ3 only).
- Optional MoE switches (`--expert-profile-read-only`, `--tf-tail`, deterministic / checksum instrumentation), all off by default.

Rejected after measurement (details in the Chinese section): tile-local SoA (fast but KLD 0.21–0.32, NaN at 8K),
k128 IQ AoS (−3.6%), VMM batch remap (fails at load), FP16 GR intermediates (≤1% ceiling), `EAGER` (not bit-identical, optional).
The card sits on its 70 W power limit throughout prefill — gains come from fewer instructions per token, not more parallelism.

### Build and run

```sh
git clone -b t4-prefill-opt https://github.com/fangtang951210/shale-t4 && cd shale-t4
bash scripts/t4/build-sm75.sh                         # -> build-sm75/strata-poly

export SHALE_DIR=$PWD SHALE_BIN=$PWD/build-sm75/strata-poly
export PYTHON=/path/to/venv/bin/python TOKENIZER=/path/to/models/tokenizer
export DRAFT_VOCAB=/path/to/models/qwen4-draft-80512-bilingual.bin STATE_DIR=/path/to/shale-state
MODEL_PATH=/path/to/models/IQ3_XXS-00001-of-00002.gguf ./scripts/t4/serve-iq3-xxs.sh start   # :8081
```

Open `http://<YOUR_NAS_IP>:8081/` for the Web UI (Monitor tab) and use `/v1/chat/completions` as an OpenAI-compatible
endpoint (`/health`, `/status`, `/metrics`, `/v1/models`, `/v1/messages` also work). See the Chinese section for every switch.

### Credits & license

Upstream [`2954-ly/shale`](https://github.com/2954-ly/shale) (MIT) · Strata / PolyStrata · ISTA-DASLab (GSQ-RCO) ·
Unsloth (UD-IQ4_XS) · [`Zagitta/gpu-unlock`](https://github.com/Zagitta/gpu-unlock) (**GPL-2.0-only**, isolated in `extras/t4g-gpu-unlock/`).
Engine code is MIT; the upstream `LICENSE` is kept unchanged.
