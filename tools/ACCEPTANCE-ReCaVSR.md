# ReCaVSR 引擎验收手册（BSAI-H3-upscale-4K v2.11.0）

本插件把上游 [ComfyUI-ReCaVSR](https://github.com/PedroMarinhoDev/ComfyUI-ReCaVSR) 的运行时核心 vendor 进 `recavsr_vendor/`，
作为 `BSAI_H3_Upscale4K` 节点里的一个引擎档，**不需要安装外部 ReCaVSR 节点包**。

本文按三道关卡验收：①权重就位 → ②离线自检（不启 ComfyUI）→ ③ComfyUI 里实跑。

---

## 关卡 1｜权重就位（1 分钟）

```powershell
Get-ChildItem "G:\BSAI-ComfyUI-intel-XPU-GPU-NPU-aki\ComfyUI\models\recavsr" | Select-Object Name,Length
```

期望恰好 4 个文件：

| 文件 | 大小（字节量级） | 作用 |
|---|---|---|
| `transformer_int8_convrot.safetensors` | 约 5.84 GB | int8 ConvRot 主干，默认档，8 GB 卡可跑 |
| `transformer.safetensors` | 约 9.88 GB | bf16 主干，质量最高档 |
| `prompt.safetensors` | 约 4 MB | 提示词嵌入 |
| `flashdecoder.safetensors` | 约 0.21 GB | LQ 条件解码器 |

**判据**：4 个都在 → 过关。缺 `prompt` / `flashdecoder` 时引擎会明确报「is missing next to …」并列出实际目录内容，不会静默跑错。

---

## 关卡 2｜离线自检（不启 ComfyUI，3~5 分钟）

```powershell
cd "G:\BSAI-ComfyUI-intel-XPU-GPU-NPU-aki"
.\python_embeded_cuda\python.exe -s .\ComfyUI\custom_nodes\BSAI-H3-upscale-4K\tools\self_test_recavsr.py --frames 21 --height 180 --width 320 --scale 4
```

（想留图就加 `--save`，写到 `ComfyUI\output\recavsr_selftest\`；想换档加 `--model transformer.safetensors` / `--kernels exact` / `--color-fix adain`。）

**期望输出**（本机实测原样）：

```
[selftest] models/recavsr -> ['transformer_int8_convrot.safetensors', 'transformer.safetensors'] (default transformer_int8_convrot.safetensors)
[selftest] VRAM free 21.9 / 23.9 GiB
[selftest] input IMAGE (21, 180, 320, 3)
[BSAI-H3-upscale] ReCaVSR block 1/1: 21 frames, transformer 8606 ms, decode 37986 ms
[selftest] output IMAGE (21, 720, 1280, 3) dtype torch.float32 range 0.000..1.000 in 55.2s (0.38 fps)
[selftest] frame-0 vs frame-1 mean abs diff 0.0933 (temporal content is preserved if > 0)
[selftest] PASS
```

**判据（5 条全中才算过）**

1. 末行是 `[selftest] PASS`；
2. 输出 shape = `(帧数, 高×scale, 宽×scale, 3)`（非方形、非 4 的倍数输入会自动对齐后裁回）；
3. `range` 落在 0~1 之间，且没有 `non-finite values`；
4. `mean abs diff` > 0（说明帧间内容真的在动，不是把同一帧复制 N 份）；
5. 每块一行 `ReCaVSR block n/m`，`m` 等于 `ceil((帧数-21)/8)+1`（21 帧以内只有 1 块）。

**退出码**：0 = 过；1 = 断言不过（看上面几行哪个 FAIL）；2 = 显存不足（脚本自己检测到 <9 GiB 可用就直接拒跑，不会硬撑）。

> 若机器上别的程序正吃满显存（例如 WorkBuddy 的 `llama-server` 常驻 19 GB），脚本会照跑但走系统内存回退，
> 耗时可能放大 10 倍以上 —— 那时先 freed GPU 再测。识别方法见「故障对照」最后一行。

---

## 关卡 3｜ComfyUI 里实跑（正式验收）

1. 用 `BSAI-ComfyUI-intel-XPU-GPU-NPU-aki_多硬件协同模式.bat` 启动（NVIDIA 会自动走 `python_embeded_cuda`）；
2. 浏览器 Ctrl+F5 硬刷新，加载你惯用的 upscale 工作流（旧的 v2.10 工作流直接能开，新加的 5 个参数会自动补默认值）；
3. `BSAI_H3_Upscale4K` 节点里 `model_name` 选 **`ReCaVSR (one-step streaming Wan2.2 VSR)`**；
4. 参数按下面配：

| 参数 | 建议值 | 说明 |
|---|---|---|
| `scale` | 2 / 4 | 模型原生 4x；2x 也支持（本机已实测过）。4K 目标在 24G 卡上建议 `recavsr_kv_offload = true` |
| `recavsr_model` | int8_convrot（默认） | 显存紧选它；要极限质量换 `transformer.safetensors` |
| `recavsr_kernels` | fast | 非 CUDA 设备会自动降级 exact 并 warning |
| `recavsr_color_fix` | none | 出现色偏再用 adain / wavelet |
| `temporal_strength` | 任意 | 引擎自带时序一致性，这一项会被自动压成 0（info 里显示 `temporal: 0.0`） |
| `detail_amount` / `softness` / `face_restore` | 照旧 | 这三项仍在本插件后处理里叠加，可正常用 |

5. 用**一段真实视频**（VHS / LoadVideo → 帧序列），不要用单张图代替：ReCaVSR 是流式视频超分，单帧也能量但看不出时序效果；
6. 看 Console / 节点 info：
   - 出现 `ReCaVSR: 21 frames 320×180 -> 1280×720 (x4 …), N blocks, int8 ConvRot transformer, fast kernels`；
   - 每块一行 `[BSAI-H3-upscale] ReCaVSR block n/m: … transformer … ms, decode … ms`；
   - info 首行 `model: ReCaVSR (one-step streaming Wan2.2 VSR) (eff_scale=4.00x)`。

**判定标准**

| 维度 | 过 | 不过的表现 |
|---|---|---|
| 尺寸 | 输出 = 输入 × scale | 尺寸不对 / 边缘黑边 |
| 稳定性 | 播放不闪、不抖、没有块状跳变 | 每 21/8 帧交界处闪一下（块衔接 bug） |
| 颜色 | 与原片色调一致 | 整体偏灰/偏色 → 开 adain |
| 细节 | 文字边缘、发丝、布料纹理明显更实 | 糊成一片 → 检查是否误开了 detail 过大或 kernels=exact+低分辨率 |
| 时域 | 运动物体无拖影/鬼影 | 拖影 → 降 scale 或改走 FlashVSR 档 |

**A/B 对照**：同一输入分别跑 FlashVSR / ReCaVSR / SeedVR2，同样 scale、同 detail，并排看纹理与稳定性 —— 这是判断「值不值得切到 ReCaVSR」的唯一可靠方式，别只看单帧截图。

---

## 本机实测基线（RTX 5090 Laptop 24 GB，int8 档，fast 内核，GPU 空闲）

| 用例 | 输入 | 输出 | 块 | transformer | decode | 总计 |
|---|---|---|---|---|---|---|
| 720p 单块 | 21×320×180 | 21×1280×720 | 1/1 | 8.6 s | 38.0 s | **55.2 s**（0.38 fps，2.6 s/输出帧） |
| 两块流式 | 25×128×64 | 25×512×256 | 2/2 | 17.1 + 3.5 s | 9.4 + 0.04 s | 45.7 s（0.55 fps） |
| scale2 + exact + adain | 8×224×128 | 8×448×256 | 1/1 | 2.8 s | 11.3 s | 21.6 s |
| bf16 + wavelet | 8×224×128 | 8×896×512 | 1/1 | 15.1 s | 24.1 s | 56.2 s |

结论：**解码器是瓶颈**（720p 下 1.8 s/潜帧），主干反而只占 8.6 s/21 帧。所以想提速优先砍输出分辨率或换 int8，而不是调 transformer 参数。
第二个块起 transformer 明显变便宜（3.5 s/8 帧），说明滚动 KV 工作正常、长视频不会线性劣化。

---

## 故障对照表

| 现象 | 原因 | 处理 |
|---|---|---|
| `ReCaVSR transformer not found: …` | `models/recavsr/` 没有该文件 | 按关卡 1 放权重；报错里带下载地址与目录清单 |
| `prompt.safetensors is missing next to …` | 只放了主干 | 三个辅助文件必须与所选主干同目录 |
| `needs about XX GiB of VRAM … Lower scale to about N` | 目标分辨率的活动量超卡 | 按提示降 scale，或开 `recavsr_kv_offload` |
| 跑得异常慢、GPU 利用率 100% 但频率正常 | 显存被别的程序占满 → 系统内存回退 | 关掉占卡程序；用 `nvidia-smi --query-gpu=memory.used,utilization.gpu` 确认 |
| `kernels=fast needs CUDA; running the exact reference path on xpu` | 在 Intel XPU 运行时下选了 fast | 正常提示，自动降级，不用管 |
| 块交界处闪 | 输出被外部二次处理（如逐帧换脸/插帧）打乱 | 把 face_restore 放到 ReCaVSR 之后单独一步 |
| 首次运行很慢，第二次快 | transformer+decoder 常驻内存缓存 | 正常，不用管 |

---

## 回滚 / 卸载

```powershell
cd "G:\BSAI-ComfyUI-intel-XPU-GPU-NPU-aki\ComfyUI\custom_nodes\BSAI-H3-upscale-4K"
git checkout -- bsai_h3_upscale_4k.py README.md
Remove-Item -Recurse -Force recavsr_vendor, tools
# 权重可选删除
Remove-Item -Recurse -Force "G:\BSAI-ComfyUI-intel-XPU-GPU-NPU-aki\ComfyUI\models\recavsr"
```

权重目录独立于插件，删掉插件不影响其它引擎；删权重只影响 ReCaVSR 这一档。

---

## 当前改动清单（未提交 git）

| 文件 | 改动 |
|---|---|
| `bsai_h3_upscale_4k.py` | ENGINE_OPTIONS 增 1 项；INPUT_TYPES 增 5 个 `recavsr_*` 参数；upscale() 增 1 个分支；DESCRIPTION 增 2 行 |
| `recavsr_vendor/` | 新增：attention/cache/dit/flashdecoder/loader/session（上游原样）+ `engine.py`（IMAGE 张量适配层）+ LICENSE/NOTICE |
| `tools/self_test_recavsr.py` | 新增：离线自检脚本 |
| `README.md` | 新增权重表、目录速查、v2.11.0 日志 |
| `models/recavsr/` | 4 个权重（已从 `G:\ComfyuiRAvsr放大4K 8G可用\模型` 移入） |

验收通过后再 `git add -A && git commit && git push`。
