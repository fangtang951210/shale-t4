# shale-t4 — 单张 NVIDIA Tesla T4 / T4G 16GB（`sm_75`、70W）跑 Qwen4-35B-A3B 的 Shale v0.8

**[English (README.md)](README.md) · [中文]** · 分支 `t4-prefill-opt`

在**一张 NVIDIA Tesla T4 / T4G（16GB GDDR6、70W、40 SM、Turing `sm_75`）**上运行 **Qwen4-35B-A3B**（MoE，40 层，10,240 个路由专家）：
读入（prefill）**1,744 – 1,938 tok/s**，出字（decode）**54 – 118 tok/s**，到 32K 上下文不掉速。自带原生 Web UI 与 OpenAI 兼容 API。

| 检索锚点 | |
|---|---|
| 显卡 | NVIDIA Tesla T4（`10de:1eb8`）· Tesla T4G（`10de:1eb4`）· 16GB · 70W TDP · 40 SM · TU104 · Turing `sm_75` |
| 模型 | Qwen4-35B-A3B —— GSQ-RCO IQ3_XXS 或 UD-IQ4_XS（GGUF） |
| 引擎 | Shale v0.8.0（`strata-poly`，CUDA 12.x / 13.x，Linux） |
| 成绩 | 读入 1,744 – 1,938 tok/s · 出字 54 – 118 tok/s · 32K 不掉速 · 零精度退化（`meanKLD = 0`、`ΔPPL = 0.000%`） |
| 硬件手册 | T4G 1/4 Tensor Core 软锁解锁 · 关 ECC 换 1 GiB 显存与带宽 |

---

## 一句话总结

- **和 RTX 2080 Ti 同为 `sm_75`，瓶颈完全不同。** T4 / T4G 只有 40 个 SM（2080 Ti 是 68 / 92 个），显存 **16GB 而不是 22GB**，
  显存带宽约一半，**70W 功耗墙、没有外接供电**，而且**只有一张卡**（没有 NVLink，不能用 `--tp 2`）。上游 Shale 把 10,240 个专家
  全部常驻在两张卡里；T4 上只能放下 **66 – 92%**，其余从 SSD 按需读入。所以这里的活是专家换页路径、KV 环和功耗墙，不是张量核并行度。
- **日常用 GSQ-RCO IQ3_XXS**（出字最快，专家驻留率最高）。**UD-IQ4_XS** 是质量优先线（写代码 / JSON 时加 DFlash2）。
- **两个硬件解锁，都实测过：** T4G 出厂 Tensor Core 是 1/4 速率（解锁后 FP16 14.9 → 41.2 TFLOPS）；ECC 出厂默认开着，占掉 1 GiB（15,360 → 16,384 MiB）。
- **真正起作用的软件修复有四项**（PLE 行预取、KV 环回绕腐坏根修、`--kv-resident 65536`、MTP 窄环规避），都已经写进启服脚本，
  只有出问题时才需要了解。
- **所有数字都是真卡实测**，单卡、70W。站不住的方向列在[已证伪的死胡同](#六已证伪的死胡同别重复踩坑)。

## 1. 为什么 T4 / T4G 是一道单独的题

| | Tesla T4 / T4G | 上游 Shale v0.8 的目标卡（仅作对照） |
|---|---|---|
| SM 数 | **40**（T4G：48 个里的 40 个，缺的 8 个是熔丝屏蔽，见 §3.1） | 每张 68 – 92 个，两张卡 |
| 显存 | **16GB**（开 ECC 时 15,360 MiB） | 22GB × 2 |
| 功耗 | **70W**，只有插槽供电，读入全程顶满 | 250W |
| 专家 | **UD 6,756 / 10,240 · IQ3 9,632 / 10,496 常驻显存**，其余驻留锁页主机内存 | 10,240 / 10,240 全常驻 |
| 上下文 | 实测到 32K，`--max-context 131072` | 显存内到 1M |

下面两条决定了这里的每一项优化：

1. **半驻留 MoE。** 专家要从盘里流式读入，SSD 缺页的每一次停顿都直接变成首字延迟。第一个收益来自消灭这些停顿（§3.3），不是把内核写快。
2. **70W 功耗墙。** 读入期间显卡一直顶在 70W，SM 主频在 1290 – 1590 MHz 之间随内核耗电浮动——张量核常常在等电。
   收益来自**每个词元更少的指令和能耗**，不是更多并行度。

## 2. 最终实测成绩

口径：单张 T4G，已解锁 Tensor Core，**关 ECC（16,384 MiB）**，70W，模型在 NVMe 上，新起进程，`--prompt-batch 2048`、
`--stage-ring 1`、无画像、不冻结专家、`--temperature 0`，出字 128 个词元。读入 = 提示词处理速度；出字 = 生成速度。
**出字速度与内容强相关**（草稿采纳率 17% – 93% 都有），同配置各趟之间有 ±20% 跳动。

### 读入（tok/s，`--kv-resident 65536`，冷读 = 新进程第一次读盘）

| 线 | 2K | 4K | 8K | 16K | 32K |
|---|---|---|---|---|---|
| **GSQ-RCO IQ3_XXS** | 1783 | 1882 | 1924 | **1938** | **1913** |
| **UD-IQ4_XS** | 1744 | 1828 | 1840 | 1828 | 1779 |
| 上游原版 Strata 0.2.33，同一块卡 | 806 – 840（页缓存已热） | | | | |

暖读与冷读相差 1% 以内（IQ3 2K 1778 – 1784、32K 1837 – 1903；UD 2K 1800 – 1808、32K 1714 – 1742）。
上游那一行是经 HTTP 测的，出字内容不同且草稿关闭——只作量级参照，不是同口径对照。

### 出字（tok/s，同口径）

| 线 | 2K | 8K | 16K | 32K |
|---|---|---|---|---|
| **GSQ-RCO IQ3_XXS** | **117**（暖 118） | 79（暖 108） | 87 | 75（暖 77） |
| **UD-IQ4_XS** | 58（暖 61） | 50（暖 57） | 53（暖 54） | 56（暖 52 – 56） |
| 上游原版 Strata 0.2.33，同一块卡 | 17 – 27 | | | |

**32K 不掉速。** 在 `--kv-resident 65536` 之前，读入在 16K 处有悬崖：UD **400 → 1780** tok/s，IQ3 **409 → 1890**（+345% / +362%）；
32K 从 396 / 404 升到 1725 / 1845。

### 四个中文真实场景出字（tok/s，11 条提示词，出字 512，官方 chat 模板，`--kv-resident 131072`）

| 线 | 创意写作 | 结构化 JSON / 表格 / YAML | 代码 | 多轮对话 | 11 条中位 |
|---|---|---|---|---|---|
| UD-IQ4_XS | 61.4 | 70.7 | 64.3 | 63.0 | 63.8 |
| GSQ-RCO IQ3_XXS | 74.8 | **113.3** | **115.7** | 100.1 | **106.4** |

### 零精度退化验证（teacher-forcing，冻结专家，`--kv-resident` 8192 → 65536）

| 线 | 位置数 | Top-1 一致 | meanKLD | ΔPPL |
|---|---|---|---|---|
| UD-IQ4_XS | 1800 | **1.0000** | **0** | **0.000%** |
| GSQ-RCO IQ3_XXS | 1800 | **1.0000** | **0** | **0.000%** |

65536 与 8192 走的是同一条环路径，只是环更长；不出环时逐位相同。16K / 32K 上的提升全部来自「不再出环」。

## 3. T4 / T4G 专属经验与避坑手册

### 3.1 硬件解锁 #1 —— T4G 出厂 Tensor Core 是 1/4 速率（`10de:1eb4`，仅 T4G）

我们实测确认：T4G（TU104）出厂时 Tensor Core 处在 `SS0/SS1` **软锁状态，只有 1/4 速率**。同一块卡，70W：

| 指标 | 锁定态 | 解锁态 |
|---|---|---|
| 关键 MMA 指令耗时 | 32 cyc | **9.8 cyc** |
| FP16 吞吐 | 14.9 TFLOPS | **41.2 TFLOPS** |
| INT8 吞吐 | 32.5 TOPS | **71.4 TOPS** |

- **补丁（两个文件）：** [`extras/t4g-gpu-unlock/t4g-1eb4-flr-bypass.patch`](extras/t4g-gpu-unlock/t4g-1eb4-flr-bypass.patch)，
  基于上游 [`Zagitta/gpu-unlock`](https://github.com/Zagitta/gpu-unlock) `326ba8f`：`recipes.c` 把设备号 `0x1eb4` 登记为 `TU104` 卡，
  `unlock_610.c` 让 `turing_layout` 家族豁免 `PCI_EXP_DEVCAP_FLR` 检查（原版 PR #294 遇到 T4G 会报 `error=-95`——T4G 的
  DevCap 里没有 `FLReset+`，而 Turing 家族本来就不走 FLR）。
- **它在 initramfs 里、NVIDIA 驱动绑定显卡之前运行。** 不刷 VBIOS，不永久改动显卡，每次开机重新生效。
- **安全部署流程（详见 [`extras/t4g-gpu-unlock/README.md`](extras/t4g-gpu-unlock/README.md)）：**
  1. 把 `initrd` 与 GRUB 配置各备份到别的盘。
  2. 准备一个**不带解锁**的兜底启动项，并确认它真能进系统。
  3. 打补丁，`make install`，加内核参数 `gpu_unlock.targets=all`，更新 GRUB / initramfs。
  4. **彻底断电冷启**（放电约 30 秒）。只做热重启是否生效没有验证过。
  5. `dmesg | grep -i gpu_unlock` 确认已处理、无 `error=-95`，再跑一遍 MMA 基准确认速率翻上来。
- **别再找缺的 8 个 SM。** T4G 是完整 TU104（48 SM）里的 40 个。我们读了熔丝状态（`NV_FUSE`）确认：缺的 8 个 SM（GPC 5）是
  **出厂 OTP 硬件熔丝写死屏蔽**的，不是寄存器软锁，纯软件不可解；70W 墙下就算解开了也没有收益。
  任何「解锁 T4G 全部 48 SM」的说法，请对方拿出可复现的实测证据。

### 3.2 硬件解锁 #2 —— 关 ECC（T4 / T4G 通用：+1 GiB 显存、更多带宽）

```sh
sudo nvidia-smi -e 0     # 关 ECC，需重启生效；恢复用：sudo nvidia-smi -e 1
```

| | ECC 开（出厂默认） | ECC 关 |
|---|---|---|
| 可用显存 | 15,360 MiB | **16,384 MiB** |
| 有效显存带宽 | 基线 | **+6 – 10%** |
| 常驻专家 | UD 6,170 / IQ3 8,804 | **UD 6,756 (+586) / IQ3 9,632 (+828)**，运行时显存专家命中率达 **95.7% (UD) / 99.7%–99.8% (IQ3)** |

代价是失去显存纠错：单机推理可以接受，长期训练请保持 ECC 开启。**本文所有数字都是 ECC 关的状态下测的。**
对半驻留 MoE 来说，1 GiB 不是余量——它就是不用再从 SSD 换入的专家。

### 3.3 软件：真正起作用的四项修复

| 修复 | 没有它时的症状 | 做了什么 |
|---|---|---|
| **`FAST_PLE` + engram-Q8_0 行预取** | 冷读时 1 – 2.8 秒的 SSD 缺页停顿 | 加载模型时就把提示词对应的 PLE 行预取出来，专用线程顶满 NVMe 队列深度，再把预取藏到加载和上一个 call 后面。冷启动与热启动差 1% 以内，结果不变（0-ULP） |
| **`UVA QSA` 环回绕腐坏根修** | IQ3：8K 崩溃 · UD：8K **静默答错** | KV 环回绕后 UVA QSA 热/冷环路径会读到腐坏数据。从根上修掉，不是规避 |
| **`--kv-resident 65536`** | 读入在 16K 掉到约 400 tok/s 的悬崖 | 到 32K 都不出环。输出逐位相同（见上表） |
| **`STRATA_MTP_KV_WINDOW=0`**（仅 IQ3） | 出字阶段 MTP 窄环第一次回绕时 `draft: an illegal memory access` | 关掉 MTP 窄环，回绕后草稿采纳率依然高。根因没找到——compute-sanitizer / cuda-gdb 下不复现。欢迎 PR |

另外移植了 **`--control-vector-scaled`**：整段进 CUDA Graph（投影模式、每层方向：`--cvec-mode project --cvec-dir per-layer`），
开销约 1%。默认不带，零开销。

**为什么是 65536 而不是 131072：** 131072 在 32K 出字更快（UD 57.7 / IQ3 83.5，对 52.2 / 61），但 IQ3 的 2K 出字从 118 掉到
81 – 94（5 趟一致，−25%），UD 2K 读入 −2.5%。日常对话几乎都在 4K 以内，所以定 65536。长文优先可以 `KV_RESIDENT=131072`，
但要清楚它**不是逐位等价**（走另一条路径，多驻留 139 / 199 个专家）。

**DFlash2 —— 只在划算的地方用。** 可选草稿模型（魔搭 `RadixArk/Qwen4-35B-A3B-Dflash2`，占 660 MiB 显存）：

| 线 | 内置 MTP | DFlash2 | 创意写作 | 结构化 | 代码 | 多轮对话 |
|---|---|---|---|---|---|---|
| UD-IQ4_XS | 63.8 | **72.1（+13%）** | 61.4 → 60.9 | 70.7 → **86.4** | 64.3 → **80.0** | 63.0 → 67.7 |
| GSQ-RCO IQ3_XXS | **106.4** | 80.5（**−24%**） | 74.8 → 67.1 | 113.3 → 95.4 | 115.7 → 100.1 | 100.1 → 73.9 |

- **IQ3 线：用自带 MTP 最快，别换。** 换 DFlash2 反跌 24%。
- **UD 线：写代码 / JSON / 表格时按需开（`DFLASH2=1`）**，散文聊天不用。
- 猜测解码的输出由目标模型逐个校验，换草稿不改答案分布。

### 3.4 确定性说明

不冻结专家时，专家落位随使用变化，同配置两趟的贪心输出**可能不逐字相同**。这是引擎既有行为，不是本分支引入的。

## 4. 从零复刻 Quick Start

### 4.1 准备

- 一张 Tesla T4 / T4G 16GB，Linux，强烈建议 NVMe
- CUDA 12.x / 13.x、CMake、Ninja、C++17 编译器
- 跑服务端的 Python 环境需要 `jinja2 regex psutil numpy`（建议单独建一个 venv）
- 模型文件（不在本仓库）：

| 线 | 文件 |
|---|---|
| GSQ-RCO IQ3_XXS | 主干 GGUF（两片） |
| UD-IQ4_XS | 主干 GGUF + engram-Q8_0 PLE GGUF |
| 两条线都要 | `qwen4-draft-80512-bilingual.bin`（可用上游 `tools/build_draft_vocab.py` 自建）· tokenizer 目录 |

### 4.2 选模型

| 选它 | 什么时候 |
|---|---|
| **GSQ-RCO IQ3_XXS**（`serve-iq3-xxs.sh`，端口 8081） | 日常聊天、写代码、出字最快——默认选它 |
| **UD-IQ4_XS**（`serve-ud-iq4xs.sh`，端口 8080） | 答案质量优先，或要用控制向量 |

### 4.3 编译、启服

```sh
git clone -b t4-prefill-opt https://github.com/fangtang951210/shale-t4 && cd shale-t4
bash scripts/t4/build-sm75.sh                 # 产物 build-sm75/strata-poly（日志 build-sm75/build.log）

export SHALE_DIR=$PWD
export SHALE_BIN=$PWD/build-sm75/strata-poly
export PYTHON=/path/to/venv/bin/python
export TOKENIZER=/path/to/models/tokenizer
export DRAFT_VOCAB=/path/to/models/qwen4-draft-80512-bilingual.bin
export STATE_DIR=/path/to/shale-state         # 运行配置、日志、pid 都落在这里

# GSQ-RCO IQ3_XXS
MODEL_PATH=/path/to/models/IQ3_XXS-00001-of-00002.gguf ./scripts/t4/serve-iq3-xxs.sh start

# UD-IQ4_XS
MODEL_PATH=/path/to/models/trunk40-UD-IQ4_XS.gguf \
PLE_GGUF=/path/to/models/Qwen4-35B-A3B-engram-Q8_0.gguf_file \
  ./scripts/t4/serve-ud-iq4xs.sh start
```

`start` 前台运行（Ctrl-C 停止并释放显存）；`DAEMON=1 <脚本> start` 放后台。其它子命令：
`stop`（停服务并确认显存回到 0）· `status` · `restart` · `logs`。

- **Web UI：** `http://<你的主机IP>:8081/`——原生 Web UI，监控面板在 **Monitor** 里。
- **API：** `GET /health` · `GET /status` · `GET /metrics` · `/metrics/prometheus` · `GET /v1/models` ·
  `POST /v1/chat/completions`（支持 `stream: true`）· `POST /v1/messages` · `/v1/completions` · `/v1/responses`

```sh
curl http://<你的主机IP>:8081/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b-gsq-rco-iq3xxs-t4","messages":[{"role":"user","content":"用一句话介绍你自己"}],"max_tokens":200}'
```

响应带 `usage` 和 `timings`（读入 / 出字速度、草稿采纳数）。设了 `API_KEY` 时加 `-H "Authorization: Bearer <key>"`。

### 4.4 环境变量速查表

| 变量 | 默认 | 说明 |
|---|---|---|
| `HOST` / `PORT` | `0.0.0.0` / `8081`（UD 为 `8080`） | 监听地址与端口；只给本机用就 `HOST=127.0.0.1` |
| `API_KEY` | 空 | 设了就要求 `Authorization: Bearer <key>`；绑 `0.0.0.0` 时建议设 |
| `CTX` | `131072` | `--max-context` |
| `KV_RESIDENT` | `65536` | 显存常驻 KV 行数；长文优先可设 `131072`（见 §3.3） |
| `CVEC` | `0` | `1` = 投影控制向量，需给 `CVEC_PATH`；可选 `CVEC_SCALE`、`CVEC_LAYERS`（默认 `8,33`） |
| `PROFILE` | `0` | `1` = 用专家画像选常驻专家，需给 `PROFILE_PATH`；`PROFILE_RW=1` 允许回写 |
| `EAGER` | `0` | `1` = `CUDA_MODULE_LOADING=EAGER`：2K 读入 +6 – 7%，数值不逐位相同 |
| `DFLASH2` | `0`（仅 UD） | `1` = 换 DFlash2 草稿模型，`DFLASH2_DIR` 指向含 `model.safetensors` + `config.json` 的目录 |
| `MTP_SLIM` | `0`（仅 IQ3） | `1` = 恢复引擎默认 MTP 窄环（8K 上下文会崩，仅供调试） |
| `STAGE_RING` | `1` | `0` = 不带 `--stage-ring 1` |
| `SANDBOX` | `0` | `1` = 在把 `$HOME` 设为只读的挂载命名空间里启服 |

引擎的 `STRATA_*` 调优开关都写在启服脚本里，不需要手动 export。
上游自带的 `presets/tesla-t4-16gb.sh` 是较早的显存预算参考配置（`--kv-resident 8192`，未实测），请优先用启服脚本。

## 5. 项目目录地图（只列 T4 相关入口）

| 路径 | 是什么 |
|---|---|
| [`README.md`](README.md) · [`README_ZH.md`](README_ZH.md) | 本文档，英文与中文 |
| [`scripts/t4/build-sm75.sh`](scripts/t4/build-sm75.sh) | 编译 `strata-poly`，为 `sm_75` 生成真实 SASS（`CMAKE_CUDA_ARCHITECTURES=75-real`） |
| [`scripts/t4/serve-iq3-xxs.sh`](scripts/t4/serve-iq3-xxs.sh) · [`serve-ud-iq4xs.sh`](scripts/t4/serve-ud-iq4xs.sh) | 一键启服脚本：Web UI + OpenAI 兼容 API，实测参数已内置 |
| [`extras/t4g-gpu-unlock/`](extras/t4g-gpu-unlock/) | T4G Tensor Core 解锁补丁与安全部署指南（**GPL-2.0-only**） |
| [`terminal/serve/server.py`](terminal/serve/server.py) | 上游 HTTP 服务端 / Web UI |
| [`presets/tesla-t4-16gb.sh`](presets/tesla-t4-16gb.sh) | 上游的 T4 参考预设（未实测） |
| [`docs/upstream/`](docs/upstream/) | 上游原版 README 归档 |
| `engine/` | 引擎源码 |

## 6. 已证伪的死胡同（别重复踩坑）

每一项都在同一块 16GB 卡上做了 ABAB 对照，**都没有合入**：

| 方向 | 看起来 | 实际 | 为什么否决 |
|---|---|---|---|
| **70W 墙下 `i8m` 发射 / 延迟受限** | 加并行度有用 | 所有 MoE int8 启动都是发射/延迟受限，不是张量受限也不是显存受限：IMMA 管线活跃 5 – 16%，SM 吞吐 20 – 37%，DRAM 吞吐 25 – 50%，显卡一直顶在 70W | 该降指令数、降能耗；加并行度只会更费电 |
| k128 IQ AoS（`STRATA_PF_I8M_K128` bit 7） | 新增 30 个内核实例，STACK = 0、LOCAL = 0 | IQ3 4K 读入 1972 → 1900（**−3.6%**） | 负收益 |
| 整层 SoA（IQ3，`STRATA_T4_SOA_LAYERS=1`） | 读入 +4.9%，出字 86 → 118 | meanKLD 0.215（2K）/ 0.321（4K），TF 困惑度 **+396% / +4883%**，Top-1 62% / 47%，8K 出 **NaN**；UD 读入 −8.9% | 快，但数值是错的 |
| GR 走 FP16 中间激活（UD） | 省字节 | `q4_gr_norm_v4` 已跑到 251 GB/s（峰值 320）——UD GR 已逼近 GDDR6 带宽墙，上限约 1%；UD 的 up 是 Q6_K，转 Q8_0 不无损 | 放弃 |
| VMM 批量重映射（读入收尾 547 片） | 省约 48.5 ms / 趟 | 加载末尾报 `zeroing VRAM: invalid argument`，两条线都跑不起来 | 撤回，根因没查清 |
| KV 环 131072 作默认 | 32K 出字更快 | IQ3 2K 出字 −25%；严格门禁不过（meanKLD 0.12 – 0.13，Top-1 0.78） | 只作可选 |

**已知未解：** IQ3 + MTP 窄环在出字阶段第一次回绕必崩（见 §3.3 的 `STRATA_MTP_KV_WINDOW=0`）。

## 上游致谢与许可

shale-t4 是 [`2954-ly/shale`](https://github.com/2954-ly/shale) **v0.8.0** 的 fork（分支 `t4-prefill-opt`），shale 本身基于
[PolyStrata](https://github.com/simplexai-labs/PolyStrata) 与 [Strata](https://github.com/Niko1221/Strata)。上游 README 原样归档——
多卡与 22GB 配置请看它们：

- [docs/upstream/shale-v0.8-README.md](docs/upstream/shale-v0.8-README.md)——上游英文 README（v0.8.0）
- [docs/upstream/shale-v0.8-README_ZH.md](docs/upstream/shale-v0.8-README_ZH.md)——上游中文 README（v0.8.0）
- [docs/upstream/polystrata-README.zh-CN.md](docs/upstream/polystrata-README.zh-CN.md)——上游继承下来的旧版简体中文 README
- [`docs/`](docs/README.md)、[`presets/`](presets/README.md)、[`benchmarks/`](benchmarks/) 下的其余内容都是上游针对其他显卡的资料

| 项目 | 用到了什么 | 许可 |
|---|---|---|
| [`2954-ly/shale`](https://github.com/2954-ly/shale) | 上游引擎本体（v0.8.0） | **MIT**——根目录 [`LICENSE`](LICENSE)，上游版权声明原样保留 |
| [PolyStrata](https://github.com/simplexai-labs/PolyStrata) / [Strata](https://github.com/Niko1221/Strata) | shale 的上游 | 见上游仓库 |
| ISTA-DASLab · GSQ-RCO | IQ3_XXS 量化方法与模型 | 见模型卡 |
| Unsloth · UD-IQ4_XS | UD 量化方法与模型 | 见模型卡 |
| [`Zagitta/gpu-unlock`](https://github.com/Zagitta/gpu-unlock) | T4G Tensor Core 解锁，本仓库的补丁基于它 | **GPL-2.0-only**，仅限 `extras/t4g-gpu-unlock/` |
| 魔搭 `RadixArk/Qwen4-35B-A3B-Dflash2` | 可选草稿模型 | 见模型卡 |

**一句话说清许可：** 引擎代码是 **MIT**；目录 `extras/t4g-gpu-unlock/` 是一份**独立的 GPL-2.0-only 补丁**，
引擎代码不链接它、也不引用它。
