# NVIDIA T4G (`10de:1eb4`) unlock patch for `Zagitta/gpu-unlock`

> **License: this directory is GPL-2.0-only.** The patch here is a derivative of
> [`Zagitta/gpu-unlock`](https://github.com/Zagitta/gpu-unlock) (the Turing unlock of
> [PR #294](https://github.com/Zagitta/gpu-unlock/pull/294), commit `326ba8f`) and is kept in `extras/`
> on purpose: it is **not** part of the MIT-licensed shale-t4 engine code.
>
> **Use at your own risk.** This changes what runs in your initramfs before the NVIDIA driver binds the
> card. It can leave the machine unbootable until you fall back to the stock boot entry. NVIDIA does not
> support any of this. Nothing here flashes the VBIOS or modifies the card permanently: the change is
> re-applied at every boot and disappears as soon as you boot without the module.

| [中文](#中文) | [English](#english) |

---

## 中文

### 补丁改了什么

文件：`t4g-1eb4-flr-bypass.patch`（基于 `326ba8f`，只动两个文件）

| 文件 | 改动 |
|---|---|
| `kernel/gpu_unlock/recipes.c` | 把设备号 `0x1eb4`（NVIDIA T4G）登记为 `TU104` 卡 |
| `kernel/gpu_unlock/unlock_610.c` | `turing_layout` 家族豁免 `PCI_EXP_DEVCAP_FLR` 检查 |

### 实测：T4G 出厂就是 1/4 Tensor Core

T4G 是 TU104 核心，出厂 Tensor Core 处在 `SS0/SS1` 软锁状态（1/4 速率），同一块卡 70 W TDP 下实测：

| 指标 | 锁定态 | 解锁态 |
|---|---|---|
| 关键 MMA 指令耗时（周期） | 32 cyc | **9.8 cyc** |
| FP16 吞吐 | 14.9 TFLOPS | **41.2 TFLOPS** |
| INT8 吞吐 | 32.5 TOPS | **71.4 TOPS** |

（都是 70 W TDP 下的实测值；功率墙是下一道瓶颈，见 shale-t4 主文档。）

### 为什么原版 PR #294 在 T4G 上报 `error=-95`

`-95` 是 `EOPNOTSUPP`。原版代码在 `unlock_transaction_claim()` 里要求**任意一张卡**都具备 PCIe Function Level Reset 能力
（`PCI_EXP_DEVCAP_FLR`），否则直接返回。T4G 的 `PCI_EXP_DEVCAP` 里没有 `FLReset+`，所以被挡在门外。
而 Turing 家族本来就不走 FLR 这条路（日志里是 `stage=flr_skipped`），这个检查对它是多余的。
补丁把这个要求限定到非 `turing_layout` 的卡，Turing 跳过，其它卡行为不变。

### 安全部署步骤

1. **先备份**：`initrd` 与 GRUB 配置各拷一份到别的盘
   ```sh
   sudo cp -a /boot/initrd.img-$(uname -r) /path/to/backup/
   sudo cp -a /boot/grub/grub.cfg /etc/default/grub /path/to/backup/
   ```
   （发行版路径不同时按实际文件为准。）
2. **准备一个不带解锁的兜底启动项**：GRUB 高级选项里的旧内核、或另一个没有 `gpu_unlock` 的启动项都可以；
   确认它能进系统再继续。也可以在 `/etc/default/grub` 里保留一份 `GRUB_CMDLINE_LINUX_DEFAULT` 原文。
3. 打补丁并安装（按上游方式，装进 initramfs）：
   ```sh
   git clone https://github.com/Zagitta/gpu-unlock && cd gpu-unlock
   git checkout 326ba8f
   git apply /path/to/t4g-1eb4-flr-bypass.patch
   make install          # 之后按上游 README 加内核参数 gpu_unlock.targets=all 并更新 GRUB/initramfs
   ```
4. **彻底断电冷启**：关机后拔电源或长按电源键放电 30 秒再开。我们的部署流程以冷启为准；只做热重启时解锁是否生效没有验证过。
5. 启动后验证：`dmesg | grep -i gpu_unlock` 看到 T4G 已处理、无 `error=-95`；再跑一遍你自己的 MMA 基准确认速率翻上来。

### 关显存 ECC：拿回 1 GiB 与带宽

```sh
sudo nvidia-smi -e 0     # 关 ECC，需重启生效；恢复用 sudo nvidia-smi -e 1
```

- 显存 `15,360 → 16,384 MiB`（+1 GiB）
- 有效带宽 **+6–10%**（没有 ECC 的每 8 字节校验开销）
- 代价：失去显存纠错。单机推理可以接受；跑长期训练或有可靠性要求请保持 ECC 开启。
- shale-t4 主文档里的所有数字都是 **ECC 关、16,384 MiB** 状态下测的。ECC 开着时驻留专家更少，速度会低一些。

### 别再找了：缺的 8 个 SM 是熔丝写死的

T4G 出厂 40 个 SM（完整 TU104 是 48）。我们读了熔丝/寄存器状态（`NV_FUSE`）确认：缺的 8 个 SM（GPC 5）是 **OTP 硬件熔丝在出厂时写死屏蔽**的，不是寄存器软锁，**不能纯软件解开**。任何声称能「解锁 T4G 全部 48 SM」的说法，请要求对方给出 `lspci` 之外的可复现实测证据。

### 回滚

1. 用第 2 步的兜底启动项进系统（或在 GRUB 里按 `e` 删掉 `gpu_unlock.targets=all` 再启动）。
2. 卸载 gpu-unlock 包，恢复备份的 GRUB 配置，`sudo update-grub`，重建 initramfs，重启。
3. ECC：`sudo nvidia-smi -e 1` 后重启。

---

## English

### What the patch does

`t4g-1eb4-flr-bypass.patch` (against `Zagitta/gpu-unlock` commit `326ba8f`, two files):

- `kernel/gpu_unlock/recipes.c` — registers device id `0x1eb4` (NVIDIA T4G) as a `TU104` card.
- `kernel/gpu_unlock/unlock_610.c` — skips the `PCI_EXP_DEVCAP_FLR` requirement for the `turing_layout` family.

### Measured: the T4G ships with 1/4-rate Tensor Cores

On the same T4G at a 70 W TDP:

| Metric | Locked | Unlocked |
|---|---|---|
| MMA instruction latency | 32 cyc | **9.8 cyc** |
| FP16 throughput | 14.9 TFLOPS | **41.2 TFLOPS** |
| INT8 throughput | 32.5 TOPS | **71.4 TOPS** |

### Why stock PR #294 fails on the T4G with `error=-95`

`-95` is `EOPNOTSUPP`. `unlock_transaction_claim()` refuses any card that does not advertise PCIe Function Level
Reset (`PCI_EXP_DEVCAP_FLR`). The T4G's `PCI_EXP_DEVCAP` has no `FLReset+`, so it is rejected — although the
Turing family never uses FLR anyway (`stage=flr_skipped`). The patch limits the check to non-`turing_layout`
families. Other cards keep the original behaviour.

### Safe deployment

1. **Back up** your `initrd` and GRUB configuration to another disk.
2. **Keep an unlocked (stock) fallback boot entry** and confirm it boots before touching anything.
3. Apply the patch, `make install`, add `gpu_unlock.targets=all` to the kernel command line and regenerate
   GRUB / the initramfs, exactly as described in the upstream README.
4. **Power-cycle cold boot**: shut down, cut the power for ~30 s, then start. Whether a warm reboot suffices was not verified.
5. Verify with `dmesg | grep -i gpu_unlock` and your own MMA benchmark.

### Disabling memory ECC

`sudo nvidia-smi -e 0` (reboot to apply; `sudo nvidia-smi -e 1` restores) gives back **1 GiB of VRAM
(15,360 → 16,384 MiB)** and about **6–10% more effective memory bandwidth**. You lose memory error correction —
fine for single-node inference, not for long training runs. All shale-t4 numbers were measured this way.

### The missing 8 SMs cannot be unlocked in software

The T4G exposes 40 SMs (a full TU104 has 48). The fuse state (`NV_FUSE`) confirms that GPC 5 was disabled by
one-time-programmable hardware fuses at the factory. It is **not** a register lock; no software can bring it back.

### Rollback

Boot the stock entry (or remove `gpu_unlock.targets=all`), uninstall the package, restore the backed-up GRUB
configuration, run `update-grub`, rebuild the initramfs and reboot. Re-enable ECC with `sudo nvidia-smi -e 1`.
