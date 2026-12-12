# -*- coding: utf-8 -*-
"""
BSAI H3 UPSCAL 4K
=================
A dedicated video super-resolution / upscaling plugin for MiniMax H3.
参考当前全球最先进的超分技术实现：
  - Real-ESRGAN (x4plus / x4plus_anime_6B / general-x4v3) —— 写实 / 动漫 / 通用 像素级超分
    同时支持标准结构(body.N.conv*)与 compact 结构(body.N.rdb1/2/3)
  - Tile + Pad 分块推理（显存友好、避免接缝）
  - FP16 / BF16 半精度极速推理
  - 帧批量（Batch）并行处理
  - 模型进程级 LRU 缓存（重复调用秒出）
  - H3 专属 latent 二次采样放大（32 像素对齐，供 H3 第二遍采样补细节）
  - DLSS 5（NVIDIA 神经渲染超分）—— DLSS SR + Neural Rendering，经 video2dlssnr 管道驱动
  - RelayVSR（一步蒸馏 Wan 视频超分）—— Wan 关键帧主干 + Flash 逐帧解码，
    走 ComfyUI 原生链路（comfy.ldm.wan.model_vsr），不依赖外部 RelayVSR 节点包
  - KandinskySR 2.0（Kandinsky 6.0 Video SR 2.0，2 步蒸馏 π-Flow）—— 复用官方
    kandinsky6-sr 节点包的 SR 管线，原生 2x / 2.25x / 4x，自带时序一致性

节点列表 / Node list:
  - BSAI H3 upscale 4K            : 视频帧 -> AI 超分高清视频帧 (pixel-domain upscale)
  - BSAI H3 upscale 4K Latent     : H3 latent -> 放大 latent (second-pass refine)
  - BSAI H3 DLSS 5 Upscale        : 视频帧 -> DLSS 5 (SR + Neural Rendering) 放大

Classic ComfyUI API (INPUT_TYPES / NODE_CLASS_MAPPINGS) for max compatibility
with ComfyUI 0.34.x and community builds.
"""
import comfy.model_management as model_management
import importlib
import os
import sys
import math
import time
import threading
import urllib.request
import shutil
import functools
import contextlib

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import cv2
    _HAS_CV2 = True
except Exception:
    _HAS_CV2 = False

import folder_paths

# Speed: let cuDNN autotune conv kernels for the fixed video-frame sizes used here.
# Measured ~2x faster on RTX 5090 vs default heuristics.
#
# NOTE(全局副作用修复): 原先在模块导入时直接设置
#   torch.backends.cudnn.benchmark = True
#   torch.backends.cudnn.allow_tf32  = True
# 这是进程级全局设置，会覆盖 ComfyUI 默认值（未加 --fast 时本应为 False），
# 并泄漏给所有其它插件（实测导致 ComfyUI-Qwen-TTS 声码器首次 decode 对大量
# 卷积形状做 cuDNN 穷举搜索，冷启单次卡约 40 分钟）。
# 现已改为 @_cudnn_fast 装饰器：仅在本插件各推理函数执行期间临时开启，
# 函数结束立即恢复进入前的原值，不再影响其它插件。
def _cudnn_fast(fn):
    """推理期间临时开启 cuDNN autotune（benchmark / allow_tf32），结束即恢复。

    嵌套调用安全：恢复的是"进入本函数前"的值，外层函数退出时再恢复成更早的值，
    最终回到进程原始状态。属性不存在（CPU-only 等）时静默跳过，不抛异常。
    """
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        b = torch.backends.cudnn
        old_bench = getattr(b, "benchmark", False)
        old_tf32 = getattr(b, "allow_tf32", False)
        try:
            try:
                b.benchmark = True
                b.allow_tf32 = True
            except Exception:
                pass
            return fn(*args, **kwargs)
        finally:
            try:
                b.benchmark = old_bench
                b.allow_tf32 = old_tf32
            except Exception:
                pass
    return wrapper

# ==== BSAI NPU 人脸检测卸载：利用 Intel NPU 减轻 GPU1 负担 ====
# 当 face_det_backend 设为 NPU / 自动 时，人脸检测走 NPU SCRFD，
# YOLOv8 检测 + ONNX 修复仍在 GPU1。NPU 不可用时自动回退到 GPU1 YOLOv8。
_NPU_DET_AVAILABLE = None  # None=未探测, True=可用, False=不可用
_NPU_DET_ERROR = ""

def _npu_detector_available():
    """探测 NPU 人脸检测是否可用（一次性）。"""
    global _NPU_DET_AVAILABLE, _NPU_DET_ERROR
    if _NPU_DET_AVAILABLE is not None:
        return _NPU_DET_AVAILABLE
    try:
        import sys, os
        # 查找 BSAI-NPU-Service 插件目录
        here = os.path.dirname(os.path.abspath(__file__))
        npu_dir = os.path.join(here, "..", "BSAI-NPU-Service")
        if os.path.isdir(npu_dir) and npu_dir not in sys.path:
            sys.path.insert(0, npu_dir)
        from bsai_npu_client import npu, npu_available
        ok = npu_available()
        if ok:
            # 实际调用一次探测（懒加载模型）
            import numpy as np
            test_img = np.zeros((64, 64, 3), dtype=np.uint8)
            _ = npu.detect_faces(test_img)
            _NPU_DET_AVAILABLE = True
            print("[BSAI-H3] NPU face detection ready (offloaded to Intel AI Boost)")
        else:
            _NPU_DET_AVAILABLE = False
            _NPU_DET_ERROR = "NPU service unavailable"
    except Exception as e:
        _NPU_DET_AVAILABLE = False
        _NPU_DET_ERROR = str(e)
        print(f"[BSAI-H3] NPU face detection unavailable: {e}")
    return _NPU_DET_AVAILABLE


def _npu_detect_faces_batch(frames, det_conf=0.35):
    """用 NPU SCRFD 批量检测人脸，返回 list of np.array (N,4) xyxy。
    与 YOLOv8 接口对齐，可直接替换。
    """
    try:
        from bsai_npu_client import npu
        results = []
        for frame in frames:
            faces = npu.detect_faces(frame)  # BGR uint8 -> list of {score, bbox, kps}
            boxes = []
            scores = []
            for f in faces:
                if f.get("score", 0) >= det_conf:
                    boxes.append(f["bbox"])  # [x1,y1,x2,y2]
                    scores.append(f.get("score", 0))
            if boxes:
                arr = np.array(boxes, dtype=np.float32)
            else:
                arr = np.zeros((0, 4), dtype=np.float32)
            results.append(arr)
        return results
    except Exception as e:
        print(f"[BSAI-H3] NPU detect faces failed (falling back): {e}")
        return None  # 返回 None 表示失败，调用方应回退到 GPU1


# ==== BSAI 插件协同 SDK：可选依赖（未安装 BSAI-ComfyUI-Orchestrator 时静默跳过） ====
# 说明：本块只做"装了编排插件就注册能力"的可选挂接。没装时降级为空实现：
# 不 print、不抛错、不影响节点逻辑；采样/推理仍走原路径（空租约 ok=True）。
# 说明：本文件为多引擎分发（flashvsr/topaz/dlss/rrdb + 子进程 + 多条 return），
# 安全插入 allocate 需重构分发方法，按最小安全原则仅 register（HUD 可见 h3_upscale 能力）。
class _BSAIOrchNullLease:  # 未装编排插件时的空租约：ok=True 视为已获租约，永不阻塞
    ok = True
    reason = "orchestrator not installed"

    def release(self, *_a, **_k):
        return None


class _BSAIOrchNull:  # 空编排客户端：保持各调用点 BSAIOrch.allocate(...) 原样可用
    @staticmethod
    def allocate(*_a, **_k):
        return _BSAIOrchNullLease()


_bsai_orch_present = False
try:
    import sys as _bsai_sys, os as _bsai_os
    _BSAI_ORCH_DIR = _bsai_os.path.join(
        _bsai_os.path.dirname(_bsai_os.path.abspath(__file__)),
        "..", "BSAI-ComfyUI-Orchestrator")
    _bsai_orch_present = _bsai_os.path.isfile(
        _bsai_os.path.join(_BSAI_ORCH_DIR, "bsai_orch_client.py"))
    if _bsai_orch_present:
        if _BSAI_ORCH_DIR not in _bsai_sys.path:
            _bsai_sys.path.insert(0, _BSAI_ORCH_DIR)
        from bsai_orch_client import BSAIOrch  # noqa: E402
        BSAIOrch.register(
            name="BSAI-H3-upscale-4K",
            kind="h3_upscale",
            hardware=["cuda"],
        )
    else:
        BSAIOrch = _BSAIOrchNull
except ImportError as _bsai_e:  # 装了但自身依赖缺失：降级，仅装了的机器才提示
    BSAIOrch = _BSAIOrchNull
    if _bsai_orch_present:
        print(f"[BSAI SDK] BSAI-H3-upscale-4K 依赖缺失(降级运行): {_bsai_e}")
except Exception as _bsai_e:  # 注册本身异常：提示但不影响插件
    BSAIOrch = _BSAIOrchNull
    print(f"[BSAI SDK] BSAI-H3-upscale-4K registration failed (ignored): {_bsai_e}")
# ==== BSAI SDK 块结束 ====

# ---------------------------------------------------------------------------
# Model registry & auto-download
# ---------------------------------------------------------------------------
MODEL_URLS = {
    "RealESRGAN_x4plus.pth": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
    "RealESRGAN_x4plus_anime_6B.pth": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth",
    "realesr-general-x4v3.pth": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth",
}
MODEL_DESCRIPTIONS = {
    "RealESRGAN_x4plus.pth": "4x photoreal (best for live-action / real humans)",
    "RealESRGAN_x4plus_anime_6B.pth": "4x anime / stylized (6 blocks, fast)",
    "realesr-general-x4v3.pth": "4x general-purpose (compact, versatile)",
}

_download_lock = threading.Lock()


def get_upscale_model_dir():
    """Return the standard ComfyUI upscale_models directory (create if needed)."""
    try:
        paths = folder_paths.get_folder_paths("upscale_models")
        if paths:
            d = paths[0]
        else:
            raise ValueError
    except Exception:
        d = os.path.join(folder_paths.base_path, "models", "upscale_models")
    os.makedirs(d, exist_ok=True)
    return d


def list_available_models():
    """List upscaler model files present in upscale_models (plus built-in candidates)."""
    d = get_upscale_model_dir()
    names = []
    try:
        for fn in sorted(os.listdir(d)):
            if fn.lower().endswith((".pth", ".safetensors", ".pt")):
                names.append(fn)
    except Exception:
        pass
    for m in MODEL_URLS:
        if m not in names:
            names.append(m)
    return names


def _download_with_progress(url, dst, label):
    """Download a model file with a simple progress indicator."""
    tmp = dst + ".part"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            total = int(resp.headers.get("Content-Length", 0))
            done = 0
            t0 = time.time()
            print(f"[BSAI H3 UPSCAL 4K] Downloading {label} ...", flush=True)
            with open(tmp, "wb") as f:
                while True:
                    chunk = resp.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
                    done += len(chunk)
                    if total:
                        pct = done / total * 100
                        spd = done / max(time.time() - t0, 1e-6) / 1e6
                        print(f"\r  {pct:5.1f}%  {done / 1e6:7.1f}/{total / 1e6:7.1f} MB  {spd:5.1f} MB/s", end="", flush=True)
            print("", flush=True)
        os.replace(tmp, dst)
        print(f"[BSAI H3 UPSCAL 4K] Saved to {dst}", flush=True)
        return True
    except Exception as e:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except Exception:
                pass
        raise RuntimeError(f"Model download failed: {e}")


def ensure_model(name):
    """Ensure a model file exists (auto-download if needed). Return absolute path."""
    d = get_upscale_model_dir()
    path = os.path.join(d, name)
    if os.path.exists(path):
        return path
    url = MODEL_URLS.get(name)
    if not url:
        raise FileNotFoundError(
            f"[BSAI H3 UPSCAL 4K] Model '{name}' not found in {d} and it is not a built-in "
            "model, so it cannot be auto-downloaded. Please place the model file there manually."
        )
    with _download_lock:
        if not os.path.exists(path):
            _download_with_progress(url, path, name)
    return path


# ---------------------------------------------------------------------------
# RRDBNet (Real-ESRGAN architecture) — supports BOTH standard and compact layouts
# ---------------------------------------------------------------------------
def _make_layer(block, num_layers):
    layers = []
    for _ in range(num_layers):
        layers.append(block())
    return nn.Sequential(*layers)


class ResidualDenseBlock_5C(nn.Module):
    """Residual Dense Block (single) used by RRDBNet."""

    def __init__(self, num_feat=64, num_grow_ch=32):
        super().__init__()
        self.conv1 = nn.Conv2d(num_feat, num_grow_ch, 3, 1, 1)
        self.conv2 = nn.Conv2d(num_feat + num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv3 = nn.Conv2d(num_feat + 2 * num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv4 = nn.Conv2d(num_feat + 3 * num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv5 = nn.Conv2d(num_feat + 4 * num_grow_ch, num_feat, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x):
        x1 = self.lrelu(self.conv1(x))
        x2 = self.lrelu(self.conv2(torch.cat((x, x1), 1)))
        x3 = self.lrelu(self.conv3(torch.cat((x, x1, x2), 1)))
        x4 = self.lrelu(self.conv4(torch.cat((x, x1, x2, x3), 1)))
        x5 = self.conv5(torch.cat((x, x1, x2, x3, x4), 1))
        return x5 * 0.2 + x


class _CompactBlock(nn.Module):
    """Compact block: 3 RDBs in series + 0.2 residual (Real-ESRGAN compact layout)."""

    def __init__(self, num_feat=64, num_grow_ch=32):
        super().__init__()
        self.rdb1 = ResidualDenseBlock_5C(num_feat, num_grow_ch)
        self.rdb2 = ResidualDenseBlock_5C(num_feat, num_grow_ch)
        self.rdb3 = ResidualDenseBlock_5C(num_feat, num_grow_ch)

    def forward(self, x):
        out = self.rdb1(x)
        out = self.rdb2(out)
        out = self.rdb3(out)
        return out * 0.2 + x


class RRDBNet(nn.Module):
    """Enhanced SR network (Real-ESRGAN). Auto-detects scale / num_block / compact from weights."""

    def __init__(self, num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23,
                 num_grow_ch=32, scale=4, compact=False):
        super().__init__()
        self.scale = scale
        self.compact = compact
        self.num_feat = num_feat
        self.num_block = num_block
        self.num_grow_ch = num_grow_ch
        self.conv_first = nn.Conv2d(num_in_ch, num_feat, 3, 1, 1)
        if compact:
            self.body = _make_layer(lambda: _CompactBlock(num_feat, num_grow_ch), num_block)
        else:
            self.body = _make_layer(lambda: ResidualDenseBlock_5C(num_feat, num_grow_ch), num_block)
        self.conv_body = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_up1 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        if scale == 4:
            self.conv_up2 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_hr = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_last = nn.Conv2d(num_feat, num_out_ch, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x):
        # NOTE: Real-ESRGAN (x4plus/anime_6B/general-x4v3) trained WITHOUT activation
        # after conv_first. Adding LeakyReLU here shifts features into a nonlinear
        # regime and causes a global dark + red/magenta color cast (verified against
        # spandrel reference implementation). Keep conv_first activation-free.
        feat = self.conv_first(x)
        body_feat = self.conv_body(self.body(feat))
        feat = feat + body_feat
        feat = self.lrelu(self.conv_up1(F.interpolate(feat, scale_factor=2, mode="nearest")))
        if self.scale == 4:
            feat = self.lrelu(self.conv_up2(F.interpolate(feat, scale_factor=2, mode="nearest")))
        out = self.conv_last(self.lrelu(self.conv_hr(feat)))
        return out


def _detect_arch(state):
    """
    Detect architecture + hyper-parameters from a Real-ESRGAN family state dict.

    Returns:
      ("rrdb", dict(num_block, scale, num_feat, num_grow_ch, compact)) for
              RRDBNet (x4plus / anime_6B) and its compact layout (general-x4v3
              is SRVGG though, see below).
      ("srvgg", dict(num_feat)) for SRVGGNetCompact (realesr-general-x4v3).
    """
    # --- RRDBNet (standard + compact): has conv_first + body.N.{rdb1,rdb2,rdb3} ---
    if "conv_first.weight" in state and "body.0.rdb1.conv1.weight" in state:
        compact = True
        k0 = "body.0.rdb1.conv1.weight"
    elif "conv_first.weight" in state and "body.0.conv1.weight" in state:
        compact = False
        k0 = "body.0.conv1.weight"
    else:
        compact = None
        k0 = None

    if compact is not None:
        num_block = 0
        while True:
            if compact and f"body.{num_block}.rdb1.conv1.weight" in state:
                num_block += 1
            elif (not compact) and f"body.{num_block}.conv1.weight" in state:
                num_block += 1
            else:
                break
        if num_block == 0:
            raise RuntimeError(
                "[BSAI H3 UPSCAL 4K] Cannot recognize this model as a Real-ESRGAN (RRDBNet) "
                "architecture. Only Real-ESRGAN x4plus / anime_6B / general-x4v3 are supported."
            )
        scale = 4 if "conv_up2.weight" in state else 2
        num_feat = state["conv_first.weight"].shape[0]
        num_grow_ch = state[k0].shape[0]
        return "rrdb", dict(num_block=num_block, scale=scale, num_feat=num_feat,
                            num_grow_ch=num_grow_ch, compact=compact)

    # --- SRVGGNetCompact (realesr-general-x4v3): body.N alternating Conv / PReLU ---
    if "body.0.weight" in state and "body.0.bias" in state and "body.1.weight" in state:
        num_feat = state["body.0.weight"].shape[0]
        return "srvgg", dict(num_feat=num_feat)

    # --- DAT (Dynamic Attention Transformer): layers.N.blocks.M.attn ---
    if "conv_first.weight" in state and any(k.startswith("layers.0.blocks.0.attn.") for k in state):
        num_layers = 0
        while f"layers.{num_layers}.conv.weight" in state:
            num_layers += 1
        scale = 4 if "upsample.2.weight" in state else 2
        num_feat = state["conv_first.weight"].shape[0]
        return "dat", dict(num_layers=num_layers, scale=scale, num_feat=num_feat)

    raise RuntimeError(
        "[BSAI H3 UPSCAL 4K] Cannot recognize this model as a Real-ESRGAN family "
        "architecture. Only Real-ESRGAN x4plus / anime_6B / general-x4v3 are supported."
    )


class SRVGGNetCompact(nn.Module):
    """
    SRVGGNetCompact — the tiny general-purpose 4x model (realesr-general-x4v3).
    body: alternating Conv2d (even index) + PReLU (odd index), tail Conv out=3*scale^2,
    then a single PixelShuffle. Layers are reconstructed from the state dict keys.
    """

    def __init__(self, state):
        super().__init__()
        body = nn.ModuleList()
        i = 0
        while True:
            wkey = f"body.{i}.weight"
            if wkey not in state:
                break
            bkey = f"body.{i}.bias"
            w = state[wkey]
            if bkey in state:
                body.append(nn.Conv2d(w.shape[1], w.shape[0], 3, 1, 1))
            else:
                body.append(nn.PReLU(num_parameters=w.shape[0]))
            i += 1
        self.body = body
        # tail conv determines upscale factor (out == 3 * scale^2)
        tail_out = body[-1].out_channels
        self.scale = int(round(math.sqrt(max(tail_out // 3, 1)))) if tail_out % 3 == 0 else 1
        self.pixel_shuffle = nn.PixelShuffle(self.scale)

    def forward(self, x):
        out = x
        for layer in self.body:
            out = layer(out)
        out = self.pixel_shuffle(out)
        # SRVGGNetCompact learns the residual: add back the nearest-upsampled input.
        base = F.interpolate(x, scale_factor=self.scale, mode="nearest")
        return out + base


# ---------------------------------------------------------------------------
# Model cache (process-wide, keyed by path + dtype)
# ---------------------------------------------------------------------------
_model_cache = {}
_model_cache_lock = threading.Lock()


def _normalize_state_dict_keys(state):
    """Normalize various community model key formats to the canonical
    conv_first / body.N.rdbM.convK / conv_body / conv_upN / conv_hr / conv_last
    format used by RRDBNet. Supports:
      - model.0 / model.1.sub.N.RDBM.convK.0 (community ESRGAN sequential format)
      - RRDB_trunk.N.RDBM.convK (old ESRGAN format)
      - conv_first / body.N.rdbM.convK (canonical Real-ESRGAN format, passthrough)
    """
    keys = list(state.keys())
    # Detect format
    has_model_format = any(k.startswith("model.0.") for k in keys)
    has_rrdb_trunk = any(k.startswith("RRDB_trunk.") for k in keys)

    if not has_model_format and not has_rrdb_trunk:
        return state  # already canonical

    new_state = {}
    for k, v in state.items():
        nk = k
        # Format 1: model.0 / model.1.sub.N.RDBM.convK.0 (community sequential)
        if k.startswith("model.0."):
            nk = "conv_first." + k[len("model.0."):]
        elif k.startswith("model.1.sub."):
            rest = k[len("model.1.sub."):]
            # Check if it's an RRDB block: N.RDBM.convK.0.weight/bias
            m = re.match(r"^(\d+)\.RDB(\d+)\.conv(\d+)\.0\.(weight|bias)$", rest)
            if m:
                block_idx, rdb_idx, conv_idx, wb = m.groups()
                nk = f"body.{block_idx}.rdb{rdb_idx}.conv{conv_idx}.{wb}"
            else:
                # Last sub layer is conv_body (e.g. model.1.sub.23.weight)
                m2 = re.match(r"^(\d+)\.(weight|bias)$", rest)
                if m2:
                    nk = "conv_body." + m2.group(2)
                else:
                    nk = k  # keep unknown
        elif k.startswith("model.3."):
            nk = "conv_up1." + k[len("model.3."):]
        elif k.startswith("model.6."):
            nk = "conv_up2." + k[len("model.6."):]
        elif k.startswith("model.8."):
            nk = "conv_hr." + k[len("model.8."):]
        elif k.startswith("model.10."):
            nk = "conv_last." + k[len("model.10."):]
        # Format 2: RRDB_trunk.N.RDBM.convK (old ESRGAN)
        elif k.startswith("RRDB_trunk."):
            rest = k[len("RRDB_trunk."):]
            m = re.match(r"^(\d+)\.RDB(\d+)\.conv(\d+)\.(weight|bias)$", rest)
            if m:
                block_idx, rdb_idx, conv_idx, wb = m.groups()
                nk = f"body.{block_idx}.rdb{rdb_idx}.conv{conv_idx}.{wb}"
            else:
                nk = k
        # Format 3: old ESRGAN top-level layer names
        elif k.startswith("trunk_conv."):
            nk = "conv_body." + k[len("trunk_conv."):]
        elif k.startswith("upconv1."):
            nk = "conv_up1." + k[len("upconv1."):]
        elif k.startswith("upconv2."):
            nk = "conv_up2." + k[len("upconv2."):]
        elif k.startswith("HRconv."):
            nk = "conv_hr." + k[len("HRconv."):]
        # Keep canonical keys as-is
        new_state[nk] = v

    return new_state


def _load_model(path, use_fp16):
    key = (path, use_fp16, torch.cuda.is_available())
    with _model_cache_lock:
        if key in _model_cache:
            return _model_cache[key]
    if path.endswith(".safetensors"):
        from safetensors.torch import load_file
        state = load_file(path)
    else:
        state = torch.load(path, map_location="cpu", weights_only=True)
        if "params_ema" in state:
            state = state["params_ema"]
        elif "params" in state:
            state = state["params"]
    # Normalize community model key formats (model.0/model.1.sub, RRDB_trunk) to canonical
    state = _normalize_state_dict_keys(state)
    # Detect DAT before filtering (DAT uses layers.* keys, not conv_/body.)
    is_dat = ("conv_first.weight" in state and
               any(k.startswith("layers.0.blocks.0.attn.") for k in state))
    if is_dat:
        arch, params = "dat", {}
        # Use spandrel library for DAT (Dynamic Attention Transformer) models
        from spandrel import ModelLoader
        descriptor = ModelLoader().load_from_file(path)
        net = descriptor.model.eval()
        net.scale = descriptor.scale
        net._skip_compile = True  # DAT incompatible with torch.compile CUDA graphs (self.mean.type_as in-place)
        missing, unexpected = [], []
    else:
        state = {k: v for k, v in state.items() if k.startswith(("conv_", "body."))}
        try:
            arch, params = _detect_arch(state)
        except RuntimeError:
            # Generic spandrel fallback: supports DAT, OmniSR, RealPLKSR, SwinIR, HAT, etc.
            from spandrel import ModelLoader
            descriptor = ModelLoader().load_from_file(path)
            net = descriptor.model.eval()
            net.scale = descriptor.scale
            net._skip_compile = True  # spandrel models (OmniSR/RealPLKSR/etc) may be incompatible with torch.compile
            missing, unexpected = [], []
            arch = "spandrel_generic"
            params = {}
        if arch == "spandrel_generic":
            pass  # already loaded above
        elif arch == "srvgg":
            net = SRVGGNetCompact(state)
            missing, unexpected = net.load_state_dict(state, strict=True)
        else:
            net = RRDBNet(**params)
            missing, unexpected = net.load_state_dict(state, strict=False)
            if missing:
                raise RuntimeError(
                    f"[BSAI H3 UPSCAL 4K] Model weights mismatch for {os.path.basename(path)} "
                    f"(missing {len(missing)} keys, e.g. {missing[0]}). This may not be a "
                    "Real-ESRGAN (RRDBNet) checkpoint."
                )
    net.eval()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = net.to(dev)
    if use_fp16 and dev == "cuda":
        net = net.half()
    with _model_cache_lock:
        if len(_model_cache) >= 3:
            try:
                drop = next(iter(_model_cache))
                _model_cache.pop(drop)
            except Exception:
                pass
        _model_cache[key] = net
    return net


# ---------------------------------------------------------------------------
# torch.compile acceleration (fixed-shape video frames -> CUDA graphs / fusion)
# ---------------------------------------------------------------------------
_compiled_cache = {}
_compiled_cache_lock = threading.Lock()


def _detect_cuda_malloc_async():
    """Detect whether the current CUDA allocator is cudaMallocAsync, which is
    incompatible with torch.instrument cudagraph_trees (raises
    'cudaMallocAsync does not yet support checkPoolLiveAllocations').
    Returns True if cudaMallocAsync is in use.
    """
    if not torch.cuda.is_available():
        return False
    conf = os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "")
    if "cudaMallocAsync" in conf:
        return True
    try:
        backend = torch.cuda.memory._get_allocator_backend()
        return "async" in str(backend).lower()
    except Exception:
        pass
    return False


class _CompiledWrapper(nn.Module):
    """Expose model.scale/parameters while running the torch.compile graph."""

    def __init__(self, model, mode="reduce-overhead"):
        super().__init__()
        self._m = model
        self.scale = model.scale
        self.num_block = getattr(model, "num_block", None)
        # Spandrel-loaded models (DAT/OmniSR/RealPLKSR) have in-place ops
        # (e.g. self.mean = self.mean.type_as(x)) that break torch.compile
        # CUDA graphs -> skip compilation, use eager mode directly.
        if getattr(model, "_skip_compile", False):
            self._compiled = None
            print(f"[BSAI H3 UPSCAL 4K] {type(model).__name__}: _CompiledWrapper "
                  f"detected _skip_compile, using eager mode.", flush=True)
        else:
            self._compiled = torch.compile(model, mode=mode, dynamic=False)

    def forward(self, x):
        if self._compiled is None:
            return self._m(x)
        return self._compiled(x)
    def parameters(self, recurse=True):
        return self._m.parameters(recurse)


def _load_model_compiled(path, use_fp16):
    """Load model (from cache) and return a torch.compile-wrapped fast version."""
    key = (path, use_fp16, torch.cuda.is_available())
    with _compiled_cache_lock:
        if key in _compiled_cache:
            return _compiled_cache[key]
    model = None
    try:
        model = _load_model(path, use_fp16)
        # Spandrel-loaded models (DAT/OmniSR/RealPLKSR) may have in-place ops
        # incompatible with torch.compile CUDA graphs -> skip compile, use eager
        if getattr(model, "_skip_compile", False):
            # DAT/OmniSR/RealPLKSR: in-place ops break CUDA graphs, and some
            # environments lack omp.h for torch.compile C++ backend. Use eager
            # mode directly — fp16 + full-image (tile_size=0) is fast enough.
            print(f"[BSAI H3 UPSCAL 4K] {type(model).__name__}: _skip_compile detected, "
                  f"using eager mode (fp16 if enabled).", flush=True)
            with _compiled_cache_lock:
                if len(_compiled_cache) >= 2:
                    try:
                        _compiled_cache.pop(next(iter(_compiled_cache)))
                    except Exception:
                        pass
                _compiled_cache[key] = model
            return model
        # cudaMallocAsync compatibility: cudagraph_trees calls
        # checkPoolLiveAllocations which is unsupported on cudaMallocAsync.
        # Disable cudagraph_trees and fall back to mode="default" (no CUDA graph)
        # when cudaMallocAsync is detected (e.g. ComfyUI started without
        # --disable-cuda-malloc on RTX 50xx + cu130).
        if _detect_cuda_malloc_async():
            try:
                torch._inductor.config.triton.cudagraph_trees = False
            except Exception:
                pass
            print("[BSAI H3 UPSCAL 4K] cudaMallocAsync detected: using torch.compile "
                  "mode='default' (cudagraph disabled) for compatibility.", flush=True)
            wrapped = _CompiledWrapper(model, mode="default")
        else:
            # NOTE: no dummy warmup here. torch.compile captures the CUDA graph on
            # the FIRST real call with the actual video-frame shape; a differently-
            # shaped dummy would force a re-compile later (slower). First real run
            # pays the one-time compile cost, then every subsequent same-shape run
            # is fast.
            wrapped = _CompiledWrapper(model)
    except Exception as e:
        if model is None:
            raise
        print(f"[BSAI H3 UPSCAL 4K] torch.compile unavailable, falling back to eager "
              f"({type(e).__name__}: {e})", flush=True)
        wrapped = model
    with _compiled_cache_lock:
        if len(_compiled_cache) >= 2:
            try:
                _compiled_cache.pop(next(iter(_compiled_cache)))
            except Exception:
                pass
        _compiled_cache[key] = wrapped
    return wrapped


# ---------------------------------------------------------------------------
# Tile-based inference (VRAM friendly, seam-free, dtype-safe)
# ---------------------------------------------------------------------------
def _upscale_image(model, img):
    """img [B,C,H,W] on CPU float32 -> [B,C,scaledH,scaledW] float32 (stays on GPU). Batched inference."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dt = next(model.parameters()).dtype
    with torch.no_grad():
        out = model(img.to(device).to(dt))
    return out.float().clamp_(0, 1)


def _upscale_image_tiled(model, img, tile_size, tile_pad, device):
    """
    img: torch [B, C, H, W] float32 in [0,1], on CPU. BATCHED inference.
    Returns [B, C, H*scale, W*scale] float32 in [0,1] (stays on GPU).
    Tile loop pads the input first (seam-free, never cuts below kernel size).
    """
    scale = model.scale
    B = img.shape[0]
    h0, w0 = img.shape[2], img.shape[3]
    tile = int(tile_size)
    pad = max(0, int(tile_pad))
    if tile <= 0 or (h0 + 2 * pad <= tile and w0 + 2 * pad <= tile):
        try:
            return _upscale_image(model, img)
        except torch.cuda.OutOfMemoryError:
            print(f"[BSAI-H3-Upscale] Full-image OOM ({h0}x{w0} batch={B}), falling back to tiled (512)")
            torch.cuda.empty_cache()
            tile = 512
            if h0 + 2 * pad <= tile and w0 + 2 * pad <= tile:
                return _upscale_image(model, img)
    dt = next(model.parameters()).dtype

    inp = F.pad(img.to(device).to(dt), (pad, pad, pad, pad), mode="replicate")
    h_pad, w_pad = inp.shape[2], inp.shape[3]

    over = torch.zeros((B, 1, h_pad * scale, w_pad * scale), dtype=torch.float32, device=device)
    out = torch.zeros((B, 3, h_pad * scale, w_pad * scale), dtype=torch.float32, device=device)

    if h_pad <= tile:
        rows = [0]
    else:
        rows = list(range(0, h_pad - tile, tile - pad * 2))
        if rows[-1] != h_pad - tile:
            rows.append(h_pad - tile)
    if w_pad <= tile:
        cols = [0]
    else:
        cols = list(range(0, w_pad - tile, tile - pad * 2))
        if cols[-1] != w_pad - tile:
            cols.append(w_pad - tile)

    with torch.no_grad():
        for r in rows:
            for c in cols:
                th = min(tile, h_pad - r)
                tw = min(tile, w_pad - c)
                t_in = inp[:, :, r:r + th, c:c + tw]
                t_out = model(t_in).float()
                wg = torch.ones((1, 1, th, tw), dtype=torch.float32, device=device)
                p1 = min(pad, th)
                p2 = min(pad, tw)
                if r > 0:
                    wg[:, :, :p1, :] *= torch.linspace(0, 1, p1, device=device).view(1, 1, p1, 1)
                if r + th < h_pad:
                    wg[:, :, -p1:, :] *= torch.linspace(1, 0, p1, device=device).view(1, 1, p1, 1)
                if c > 0:
                    wg[:, :, :, :p2] *= torch.linspace(0, 1, p2, device=device).view(1, 1, 1, p2)
                if c + tw < w_pad:
                    wg[:, :, :, -p2:] *= torch.linspace(1, 0, p2, device=device).view(1, 1, 1, p2)
                wg_out = wg.repeat_interleave(scale, dim=2).repeat_interleave(scale, dim=3)
                out[:, :, r * scale:r * scale + th * scale, c * scale:c * scale + tw * scale] += t_out * wg_out
                over[:, :, r * scale:r * scale + th * scale, c * scale:c * scale + tw * scale] += wg_out

    out = out[:, :, pad * scale:(pad + h0) * scale, pad * scale:(pad + w0) * scale]
    over = over[:, :, pad * scale:(pad + h0) * scale, pad * scale:(pad + w0) * scale]
    out = out / over.clamp_min(1e-6)
    return out.float().clamp_(0, 1)


def _upscale_batch(model, images, tile_size, tile_pad, batch_frames):
    """
    images: torch [B,H,W,C] float32 0..1 on CPU.
    Returns [B, H*scale, W*scale, C] float32 0..1 on CPU.

    BATCHED inference: entire chunk is inferred in ONE forward pass (not per-frame),
    eliminating per-frame GPU kernel launch overhead. Results stay on GPU within
    the chunk, then one .cpu() per chunk keeps VRAM bounded for long videos.
    """
    if images.ndim != 4 or images.shape[3] != 3:
        raise ValueError("BSAI H3 UPSCAL 4K expects IMAGE frames of shape [B,H,W,3]")
    b = images.shape[0]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    im = images.permute(0, 3, 1, 2).contiguous()  # [B,C,H,W] on CPU

    results = []
    chunk = max(1, int(batch_frames))
    _batched_ok = True
    for start in range(0, b, chunk):
        chunk_im = im[start:start + chunk]  # [chunk,C,H,W] on CPU
        if _batched_ok:
            try:
                chunk_out = _upscale_image_tiled(model, chunk_im, tile_size, tile_pad, device)
            except torch.cuda.OutOfMemoryError:
                print(f"[BSAI-H3-Upscale] Batched OOM (chunk={chunk_im.shape[0]}), falling back to per-frame")
                torch.cuda.empty_cache()
                _batched_ok = False
                chunk_out = None
        if not _batched_ok:
            # per-frame fallback
            frame_outs = []
            for fi in range(chunk_im.shape[0]):
                fo = _upscale_image_tiled(model, chunk_im[fi:fi+1], tile_size, tile_pad, device)
                frame_outs.append(fo)
            chunk_out = torch.cat(frame_outs, dim=0)
        results.append(chunk_out.cpu())
        del chunk_out
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
    out_t = torch.cat(results, dim=0)  # [B, C, H*scale, W*scale] fp32
    return out_t.permute(0, 2, 3, 1).contiguous()  # [B, H, W, C]


# ---------------------------------------------------------------------------
# Temporal consistency + detail enhancement (motion-compensated video refine)
# ---------------------------------------------------------------------------
# The per-frame CNN upscaler is temporally independent: on video, uncorrelated
# per-frame noise makes static regions shimmer / flicker. We fix this with a
# light Farneback optical-flow step (computed on the LR frames, rescaled to SR):
# each SR frame is blended with its motion-compensated neighbours; the blend
# weight is attenuated by local motion magnitude so fast/occluded areas do not
# ghost. Then an optional separable-Gaussian unsharp-mask adds crisp detail.
# All heavy math stays on GPU; only the LR flow is computed on CPU (cheap).

def _frame_gray(frame_np):
    """frame_np [h,w,3] float32 0-1 -> grayscale uint8 for Farneback (faster)."""
    img = np.clip(frame_np, 0, 1)
    g = img.astype(np.float32).mean(axis=2)
    return (g * 255.0).astype(np.uint8)


def _compute_flow_pairs(lr_np, max_size=512):
    """
    lr_np: [B,h,w,3] float32 0-1 numpy.
    Returns list of len B-1: flows[i] = optical flow from frame i to frame i+1
    (h,w,2) float32, in *original LR* pixel coordinates (rescaled back up).
    Downscales internally to speed up Farneback; flow is upsampled to LR size.
    """
    if not _HAS_CV2 or lr_np is None or lr_np.shape[0] < 2:
        return []
    h, w = lr_np.shape[1], lr_np.shape[2]
    B = lr_np.shape[0]
    ds = 1.0
    th, tw = h, w
    if max(max(h, w), 1) > max_size:
        ds = max_size / float(max(h, w))
        th, tw = max(2, int(round(h * ds))), max(2, int(round(w * ds)))
    prev = cv2.resize(_frame_gray(lr_np[0]), (tw, th), interpolation=cv2.INTER_AREA)
    flows = []
    for i in range(1, B):
        cur = cv2.resize(_frame_gray(lr_np[i]), (tw, th), interpolation=cv2.INTER_AREA)
        f = cv2.calcOpticalFlowFarneback(prev, cur, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        if ds != 1.0:
            f = cv2.resize(f, (w, h), interpolation=cv2.INTER_LINEAR) / ds
        flows.append(f.astype(np.float32))
        prev = cur
    return flows


_SR_GRID_CACHE = {}


def _sr_grid(H, W, device):
    """Cached normalized coordinate grid [1,H,W,2] (align_corners) for the SR size."""
    key = (H, W, str(device))
    g = _SR_GRID_CACHE.get(key)
    if g is None:
        yy, xx = torch.meshgrid(torch.arange(H, device=device),
                                torch.arange(W, device=device), indexing="ij")
        gx = xx.float() * 2.0 / max(W - 1, 1) - 1.0
        gy = yy.float() * 2.0 / max(H - 1, 1) - 1.0
        g = torch.stack([gx, gy], dim=-1).unsqueeze(0)
        if len(_SR_GRID_CACHE) > 4:
            _SR_GRID_CACHE.clear()
        _SR_GRID_CACHE[key] = g
    return g


def _warp_flow(img, ft, grid):
    """
    img [1,3,H,W] cuda; ft [1,2,H,W] SR-space flow (cuda); grid cached [1,H,W,2].
    Warps img by ft (queries img at position p + ft). Returns [1,3,H,W].
    """
    H, W = img.shape[2], img.shape[3]
    fx = ft[:, 0:1] * (2.0 / max(W - 1, 1))
    fy = ft[:, 1:2] * (2.0 / max(H - 1, 1))
    g = grid.to(img.dtype) + torch.cat([fx, fy], dim=1).permute(0, 2, 3, 1)
    return F.grid_sample(img, g, mode="bilinear", padding_mode="border", align_corners=True)


def _flow_motion_weight(ft):
    """Per-pixel confidence: high motion (large flow) contributes less (avoids ghosting).
    ft [1,2,H,W] -> [1,1,H,W] in [0,1]."""
    mag = ft.norm(dim=1, keepdim=True)
    sig = max(ft.shape[2], ft.shape[3]) * 0.05
    return torch.exp(-mag / max(sig, 1e-3))


def _lce_gpu(x, strength):
    """Lightweight local-contrast enhancement on [n,3,H,W] cuda float.

    Method intent (aligns with Topaz / FlashVSR 'generated texture' feel):
    enhanced = x + g * (x - local_mean) with an adaptive gain g that is strong
    on mild-contrast texture and gated near strong edges (no halos). This
    *rebuilds* texture contrast instead of only sharpening. Cheap separable
    GPU blur, negligible cost on 4K video.
    """
    if strength <= 0:
        return x
    n, C, H, W = x.shape
    ks = max(15, (min(H, W) // 8) | 1)
    ks = min(ks, 129) | 1
    if ks > 3:
        half = ks // 2
        dev, dt = x.device, x.dtype
        sig = ks / 4.0
        ax = torch.arange(-half, half + 1, dtype=torch.float32, device=dev)
        g = torch.exp(-(ax * ax) / (2 * sig * sig))
        g = (g / g.sum()).to(dt)
        k1 = g.view(1, 1, -1, 1).repeat(C, 1, 1, 1)
        k2 = g.view(1, 1, 1, -1).repeat(C, 1, 1, 1)
        local = F.conv2d(x, k1, padding=(half, 0), groups=C)
        local = F.conv2d(local, k2, padding=(0, half), groups=C)
    else:
        local = x
    d = x - local
    gate = torch.sigmoid(-d.abs() * 8.0 + 1.0)  # 1 on mild texture, ~0 on edges
    return x + strength * gate * d


def _detail_enhance_gpu(frames, amount, radius, mode="classic"):
    """
    frames [n,H,W,3] or [n,3,H,W] cuda -> multi-scale detail rebuild, same
    shape/dtype. v1.9.0: replaces the single-scale unsharp with a luminance-domain
    multi-scale DoG (small + medium) gated by a local-variance mask, so texture is
    *reconstructed* (edge/tone natural) instead of merely oversharpened; flat
    areas (skin) stay untouched to avoid a plastic look. mode='smart' additionally
    runs a light local-contrast rebuild (_lce_gpu) for generative-style texture.
    """
    if amount <= 0:
        return frames
    is_chw = (frames.ndim == 4 and frames.shape[1] == 3 and frames.shape[3] != 3)
    x = frames if is_chw else frames.permute(0, 3, 1, 2)  # [n,3,H,W]
    n, C, H, W = x.shape
    dev, dt = x.device, x.dtype

    def _blur(t, sig):
        ks = int(math.ceil(sig * 4)) | 1
        half = ks // 2
        ax = torch.arange(-half, half + 1, dtype=torch.float32, device=dev)
        g = torch.exp(-(ax * ax) / (2 * sig * sig))
        g = (g / g.sum()).to(dt)
        k1 = g.view(1, 1, -1, 1).repeat(t.shape[1], 1, 1, 1)
        k2 = g.view(1, 1, 1, -1).repeat(t.shape[1], 1, 1, 1)
        b = F.conv2d(t, k1, padding=(half, 0), groups=t.shape[1])
        b = F.conv2d(b, k2, padding=(0, half), groups=t.shape[1])
        return b

    # luminance (Rec.601) as the single detail-carrying plane
    y = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]  # [n,1,H,W]
    rs = max(0.5, float(radius))
    rm = rs * 2.4
    yb1 = _blur(y, rs)   # small scale
    yb2 = _blur(y, rm)   # medium scale
    d_small = y - yb1    # micro detail / edges
    d_mid = yb1 - yb2    # mid-frequency texture
    # local-variance gate: strong in textured/edge areas, weak on flat skin
    lv = F.avg_pool2d(d_small.abs(), kernel_size=9, stride=1, padding=4)
    vmax = lv.amax(dim=(2, 3), keepdim=True).clamp_min(1e-4)
    w = (lv / vmax).clamp(0.25, 1.0)
    det = (0.7 * d_small + 0.45 * d_mid) * w
    det = torch.clamp(det, -0.25, 0.25)
    out = x + amount * det  # luminance-detail added back to all channels (no color fringing)
    if mode == "smart":
        out = _lce_gpu(out, min(amount * 0.7, 0.40))
    return out if is_chw else out.permute(0, 2, 3, 1)


def _soften_gpu(frames, softness, radius=1.2):
    """Light softening blend to balance sharpening overshoot / blocky artifacts.

    Method borrowed from Topaz Starlight's "softness" control (its 星光 model ships
    with softness=1): after the detail-enhancement pass, blend a small fraction of
    a Gaussian-blurred copy back in. frames [n,H,W,3] or [n,3,H,W]; returns same
    layout/dtype/device. GPU separable Gaussian, reuse the same kernel builder.
    """
    if softness <= 0:
        return frames
    is_chw = (frames.ndim == 4 and frames.shape[1] == 3 and frames.shape[3] != 3)
    x = frames if is_chw else frames.permute(0, 3, 1, 2)
    n, C, H, W = x.shape
    sig = max(0.5, float(radius))
    ks = int(math.ceil(sig * 4)) | 1
    half = ks // 2
    dev, dt = x.device, x.dtype
    ax = torch.arange(-half, half + 1, dtype=torch.float32, device=dev)
    g = torch.exp(-(ax * ax) / (2 * sig * sig))
    g = (g / g.sum()).to(dt)
    k1 = g.view(1, 1, -1, 1).repeat(C, 1, 1, 1)
    k2 = g.view(1, 1, 1, -1).repeat(C, 1, 1, 1)
    xb = F.conv2d(x, k1, padding=(half, 0), groups=C)
    xb = F.conv2d(xb, k2, padding=(0, half), groups=C)
    out = x * (1.0 - softness) + xb * softness
    return out if is_chw else out.permute(0, 2, 3, 1)


def _soften_chunked(frames, softness, radius=1.2, gpu_budget=768 << 20):
    """Memory-bounded softness blend for long 4K sequences; blends in place.

    _soften_gpu needs several full-size copies (contiguous permute + blur
    buffers), which is 30GB+ for 294 frames of 3840x2176. Blend a chunk at a
    time instead, keeping GPU upload and CPU temporaries proportional to the
    chunk. Falls back to CPU per chunk if the GPU pass still runs out.
    """
    if softness <= 0:
        return frames
    is_chw = (frames.ndim == 4 and frames.shape[1] == 3 and frames.shape[3] != 3)
    n, C, H, W = (frames.shape if is_chw else
                  (frames.shape[0], frames.shape[3], frames.shape[1], frames.shape[2]))
    per_frame = C * H * W * frames.element_size()
    chunk = max(1, min(n, int(gpu_budget // per_frame)))
    gpu = torch.cuda.is_available()
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        part = (frames[s:e] if is_chw else frames[s:e].permute(0, 3, 1, 2)).contiguous()
        blended = None
        if gpu:
            try:
                blended = _soften_gpu(part.to(torch.cuda.current_device()), softness, radius).cpu()
            except torch.cuda.OutOfMemoryError:
                print(f"[BSAI-H3-Upscale] GPU OOM in softness pass (chunk={e - s}), using CPU")
                torch.cuda.empty_cache()
        if blended is None:
            blended = _soften_gpu(part, softness, radius)
        frames[s:e] = blended if is_chw else blended.permute(0, 2, 3, 1)
    return frames


def _video_temporal_detail(sr_cpu, lr_np, temporal_strength, detail_amount, detail_radius, scale, detail_mode="classic", flows=None):
    """
    sr_cpu: [B,H,W,3] float32 CPU 0-1 (already upscaled).
    lr_np:  [B,h,w,3] float32 0-1 numpy (original LR frames, for optical flow).
    flows: 可选，预先算好的光流对列表；传入时 lr_np 可以留空（省掉 ~9 GB 的原始帧缓存）。
    Returns fused + enhanced frames [B,H,W,3] CPU float32.

    Fast path: frames are staged to GPU in windows (with neighbours) in ONE
    transfer, all math runs in fp16, and the warp grid is cached per (H,W).
    """
    B = sr_cpu.shape[0]
    if (temporal_strength <= 0 and detail_amount <= 0) or B < 1:
        return sr_cpu
    # 单帧 / 无光流输入（如单图超分）时，时域一致性无意义，跳过 flow 计算
    if flows is None:
        if lr_np is None or lr_np.shape[0] < 2:
            temporal_strength = 0.0
        elif temporal_strength > 0:
            flows = _compute_flow_pairs(lr_np)
    elif temporal_strength <= 0:
        flows = None
    H, W = sr_cpu.shape[1], sr_cpu.shape[2]
    use_gpu = torch.cuda.is_available()
    dev = torch.cuda.current_device() if use_gpu else torch.device("cpu")
    half = use_gpu
    pix = H * W
    window = 8 if pix > 10_000_000 else 16
    grid = _sr_grid(H, W, dev) if flows is not None else None
    # 结果直接写回 sr_cpu 的切片：4K 长片时 [B,H,W,3] 本身就有 30+ GB，
    # 旧实现先收集 out_chunks 再 torch.cat 会额外再要一份等量内存
    # （36 GB 的片子要 36 + 36 GB），63 GB 机器直接 DefaultCPUAllocator 失败。
    # 就地写回会覆盖「上一窗口的末帧/下一窗口的首帧」这两个邻帧，所以：
    #   * 上一窗口已经写掉的末帧，先把原图存进 prev_orig；
    #   * 下一窗口要用的首帧（e）此刻还没写，仍是原图。
    prev_orig = None
    for s in range(0, B, window):
        e = min(B, s + window)
        lo = max(0, s - 1)
        hi = min(B, e + 1)
        seg = [prev_orig] if lo < s else []
        seg += [sr_cpu[i] for i in range(s, hi)]
        buf = torch.stack(seg, dim=0).to(dev).permute(0, 3, 1, 2)  # [m,3,H,W] one transfer
        if half:
            buf = buf.half()
        base = 1 if lo < s else 0
        rel = {i: base + (i - s) for i in range(s, hi)}
        if lo < s:
            rel[lo] = 0
        chunk = buf[rel[s]:rel[e - 1] + 1].clone()
        if flows is not None:
            n = chunk.shape[0]
            fused = chunk.clone()
            for j in range(n):
                i = s + j
                acc = chunk[j:j + 1].clone()
                denom = torch.ones(1, 1, H, W, device=dev, dtype=acc.dtype)
                if i > 0:
                    ft = torch.from_numpy(flows[i - 1]).float().to(dev)
                    ft = F.interpolate(ft.permute(2, 0, 1).unsqueeze(0) * scale,
                                       size=(H, W), mode="bilinear", align_corners=False)
                    if half:
                        ft = ft.half()
                    wimg = _warp_flow(buf[rel[i - 1]:rel[i - 1] + 1], ft, grid)
                    w = (temporal_strength * _flow_motion_weight(ft)).to(acc.dtype)
                    acc = acc + w * wimg
                    denom = denom + w
                if i < B - 1:
                    ft = torch.from_numpy(flows[i]).float().to(dev)
                    ft = F.interpolate(ft.permute(2, 0, 1).unsqueeze(0) * scale,
                                       size=(H, W), mode="bilinear", align_corners=False)
                    if half:
                        ft = ft.half()
                    wimg = _warp_flow(buf[rel[i + 1]:rel[i + 1] + 1], ft, grid)
                    w = (temporal_strength * _flow_motion_weight(ft)).to(acc.dtype)
                    acc = acc + w * wimg
                    denom = denom + w
                fused[j:j + 1] = acc / denom.clamp_min(1e-4)
            chunk = fused
        if detail_amount > 0:
            chunk = _detail_enhance_gpu(chunk, detail_amount, detail_radius, detail_mode)
        # 就地写回本次窗口（buf 已是独立拷贝，不会读到被覆盖的邻帧）
        if e < B:
            nxt_prev = sr_cpu[e - 1].clone()  # 下一窗口要当 lo 邻帧用的原图
        else:
            nxt_prev = None
        sr_cpu[s:e] = chunk.float().permute(0, 2, 3, 1)
        prev_orig = nxt_prev
    return sr_cpu


# ---------------------------------------------------------------------------
# Face restoration (small / distant broken faces)
# YOLOv8-Face detect -> GFPGAN / CodeFormer ONNX restore -> seamless blend back.
# Zero new pip deps: uses bundled ultralytics + onnxruntime + torch's cudnn.
# ---------------------------------------------------------------------------
_FACE_CACHE: dict = {}
_ORT_DLL_READY: list = [False]


def _ensure_ort_dll() -> None:
    """onnxruntime CUDA EP needs cudnn/cublas DLLs; they ship inside torch/lib."""
    if _ORT_DLL_READY[0]:
        return
    try:
        import site
        for p in site.getsitepackages():
            d = os.path.join(p, "torch", "lib")
            if os.path.isdir(d) and os.path.exists(os.path.join(d, "cudnn64_9.dll")):
                os.add_dll_directory(d)
                break
    except Exception:
        pass
    _ORT_DLL_READY[0] = True


def _face_models(mode: str):
    """Lazy-load (and cache) detector + restorer for a face mode."""
    key = mode
    if key in _FACE_CACHE:
        return _FACE_CACHE[key]
    _ensure_ort_dll()
    import onnxruntime as ort
    from ultralytics import YOLO
    base = getattr(folder_paths, "models_dir", "models")
    det_path = os.path.join(base, "ultralytics", "bbox", "face_yolov8m.pt")
    if not os.path.exists(det_path):
        for cand in ("face_yolov8s.pt", "face_yolov8n.pt"):
            p2 = os.path.join(base, "ultralytics", "bbox", cand)
            if os.path.exists(p2):
                det_path = p2
                break
    if mode == "CodeFormer":
        onnx_path = os.path.join(base, "insightface", "codeformer.onnx")
        if not os.path.exists(onnx_path):
            onnx_path = os.path.join(base, "facerestore_models", "codeformer.onnx")
    else:
        onnx_path = os.path.join(base, "facerestore_models", "GFPGANv1.4.onnx")
        if not os.path.exists(onnx_path):
            onnx_path = os.path.join(base, "facerestore_models", "GFPGANv1.3.onnx")
    if not os.path.exists(det_path):
        raise FileNotFoundError("face detector not found (ultralytics/bbox/face_yolov8*.pt)")
    if not os.path.exists(onnx_path):
        raise FileNotFoundError(f"face restore model not found: {onnx_path}")
    sess = ort.InferenceSession(
        onnx_path,
        providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    det = YOLO(det_path)
    in_names = [i.name for i in sess.get_inputs()]
    print(f"[BSAI-H3] face restore onnx inputs: {in_names} (expect [input, weight] for CodeFormer)")
    _FACE_CACHE[key] = (det, sess)
    return det, sess


def _face_param_estimate(ratio, mode, blend, fidelity):
    """v2.7.0: 抽取单张脸的修复参数计算（strength / blend_eff / fid_eff / is_small），
    供 _restore_faces_frame 与 _face_restore_frames 的时域参数平滑共用。"""
    is_small = ratio < 0.02
    if ratio >= 0.05:
        strength = 1.0
    elif ratio >= 0.02:
        strength = 0.85 + (ratio - 0.02) / 0.03 * 0.15  # 0.85 -> 1.0
    else:
        strength = min(0.85, 0.65 + ratio * 10)  # 0.65 -> 0.85 (v2.3.2: reduced)
    blend_eff = blend * strength
    fid_eff = fidelity
    if mode == "CodeFormer":
        if is_small:
            # small faces: slight fidelity reduction for regeneration (v2.3.2 cap)
            fid_eff = max(0.55, fidelity - (0.02 - ratio) * 7.5)
        else:
            fid_eff = min(1.0, fidelity + (1.0 - strength) * 0.15)
    return is_small, strength, blend_eff, fid_eff


def _face_box_match(cur_box, prev_boxes, iou_thr=0.30, dist_gate=0.60):
    """v2.7.0: 跨帧人脸匹配。优先 IoU；快速移动/尺寸变化导致 IoU 断裂时，
    用中心距离 + 尺寸比 gating 续链（对标 HitPaw portrait_restore 的时空对齐，
    减少断链重检造成的修复强度跳变）。返回 (best_pi, kind) 或 (-1, None)。"""
    cx1, cy1, cx2, cy2 = [float(v) for v in cur_box]
    cw, ch = cx2 - cx1, cy2 - cy1
    carea = max(cw * ch, 1.0)
    best_iou, best_pi = 0.0, -1
    for pi in range(len(prev_boxes)):
        px1, py1, px2, py2 = [float(v) for v in prev_boxes[pi]]
        ix1, iy1 = max(cx1, px1), max(cy1, py1)
        ix2, iy2 = min(cx2, px2), min(cy2, py2)
        if ix2 > ix1 and iy2 > iy1:
            inter = (ix2 - ix1) * (iy2 - iy1)
            parea = max((px2 - px1) * (py2 - py1), 1.0)
            iou = inter / (carea + parea - inter)
            if iou > best_iou:
                best_iou, best_pi = iou, pi
    if best_pi >= 0 and best_iou > iou_thr:
        return best_pi, "iou"
    # ---- center-distance gating（IoU 断裂时续链）----
    cxc, cyc = (cx1 + cx2) / 2.0, (cy1 + cy2) / 2.0
    best_d, best_pi2 = None, -1
    for pi in range(len(prev_boxes)):
        px1, py1, px2, py2 = [float(v) for v in prev_boxes[pi]]
        pxc, pyc = (px1 + px2) / 2.0, (py1 + py2) / 2.0
        diag = max((cw + ch + (px2 - px1) + (py2 - py1)) / 4.0, 1.0)
        d = ((cxc - pxc) ** 2 + (cyc - pyc) ** 2) ** 0.5
        sr = max(cw, ch) / max(max(px2 - px1, py2 - py1), 1.0)
        if d < dist_gate * diag and 0.5 <= sr <= 2.0:
            if best_d is None or d < best_d:
                best_d, best_pi2 = d, pi
    if best_pi2 >= 0:
        return best_pi2, "dist"
    return -1, None


def _restore_faces_frame(img, boxes, sess, mode, blend, fidelity=0.75,
                         blend_eff_override=None, fid_eff_override=None):
    """Restore every detected face in one BGR/RGB uint8 frame (numpy), blend back.

    v2.2.0 small-face overhaul (针对全身照中远景小脸模糊/变形):
      (1) inverted adaptive strength: SMALL faces get STRONGER restoration
          (they carry too little real detail and need generative rebuild),
          while large faces stay fidelity-first;
      (2) small-face CodeFormer fidelity is lowered (more regeneration) so
          broken tiny features are actually reconstructed instead of preserved;
      (3) flip-TTA is always on for small faces (stability on tiny crops);
      (4) small-face crops get an extra 2x pre-upscale before letterbox so
          the face occupies more of the 512x512 input canvas.
    Also keeps: aspect-preserving letterbox into 512x512, elliptical blend
    mask centred on the face bbox, generous vertical padding.
    """
    H, W = img.shape[:2]
    out = img.copy()
    for b in boxes:
        x1, y1, x2, y2 = [float(v) for v in b]
        w, h = x2 - x1, y2 - y1
        if w < 8 or h < 8:
            continue
        # ---- (1) inverted adaptive strength ----
        # Large face (>5% of frame): fidelity-first, full blend.
        # Medium (2-5%): slightly reduced blend to keep identity.
        # Small (<2%): STRONGER restoration — tiny faces lack real detail
        # and need generative rebuild; lowering strength here was the root
        # cause of "small faces stay blurry / misshapen".
        ratio = (w * h) / float(max(H * W, 1))
        # v2.7.0: 参数计算统一走 _face_param_estimate；时域平滑可 override
        # blend_eff / fid_eff（消除“检测框抖动 → 修复强度逐帧跳变”的闪烁）。
        is_small, strength, blend_eff, fid_eff = _face_param_estimate(
            ratio, mode, blend, fidelity)
        if blend_eff_override is not None:
            blend_eff = float(blend_eff_override)
        if fid_eff_override is not None:
            fid_eff = float(fid_eff_override)
        # generous pad (more vertical) so the whole face stays inside the crop
        pad_w, pad_h = 0.45 * w, 0.50 * h
        cx1 = max(0, int(x1 - pad_w)); cy1 = max(0, int(y1 - pad_h))
        cx2 = min(W, int(x2 + pad_w)); cy2 = min(H, int(y2 + pad_h))
        crop = img[cy1:cy2, cx1:cx2]
        ch, cw = crop.shape[:2]
        # (4) small-face extra 2x pre-upscale so the face fills more of 512
        if is_small and min(ch, cw) < 256:
            crop = cv2.resize(crop, (cw * 2, ch * 2), interpolation=cv2.INTER_CUBIC)
            ch, cw = crop.shape[:2]
        # --- aspect-preserving letterbox into 512x512 (no anisotropic stretch) ---
        S = 512
        scale = min(S / float(ch), S / float(cw))
        nh = max(1, int(round(ch * scale))); nw = max(1, int(round(cw * scale)))
        resized = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_LANCZOS4)
        canvas = np.zeros((S, S, 3), dtype=np.uint8)
        dx, dy = (S - nw) // 2, (S - nh) // 2
        canvas[dy:dy + nh, dx:dx + nw] = resized
        inp = canvas.astype(np.float32) / 255.0
        inp = inp.transpose(2, 0, 1)[None]
        # CodeFormer ONNX expects [-1, 1] input range (not [0, 1])
        inp = inp * 2.0 - 1.0

        def _run(t):
            feed = {sess.get_inputs()[0].name: t}
            if len(sess.get_inputs()) > 1:  # CodeFormer: weight (fidelity)
                feed[sess.get_inputs()[1].name] = np.array([float(fid_eff)], dtype=np.float64)
            out = sess.run(None, feed)[0][0].transpose(1, 2, 0)
            # de-normalize from [-1, 1] back to [0, 1]
            return (out + 1.0) * 0.5

        # --- (3) flip-TTA: always on for small faces, else strength>=0.5 ---
        o = np.clip(_run(inp), 0, 1)
        if is_small or strength >= 0.5:
            of = np.clip(_run(inp[:, :, :, ::-1].copy()), 0, 1)
            o = 0.5 * (o + of[:, :, ::-1])
        o = (o * 255.0).astype(np.uint8)
        restored = o[dy:dy + nh, dx:dx + nw]            # drop letterbox padding
        restored = cv2.resize(restored, (cw, ch), interpolation=cv2.INTER_LANCZOS4)
        # --- elliptical mask centred on the FACE bbox (not crop centre) ---
        fx = (x1 + x2) / 2.0 - cx1
        fy = (y1 + y2) / 2.0 - cy1
        yy, xx = np.mgrid[0:ch, 0:cw].astype(np.float32)
        sx = (xx - fx) / max(w / 2.0 + 0.30 * cw, 1.0)
        sy = (yy - fy) / max(h / 2.0 + 0.35 * ch, 1.0)
        m = np.clip(1.0 - np.sqrt(sx * sx + sy * sy), 0.0, 1.0)
        m = cv2.GaussianBlur(m, (0, 0), sigmaX=max(2.0, min(cw, ch) / 28.0))
        m = m[..., None].astype(np.float32)
        fused = blend_eff * restored.astype(np.float32) + (1.0 - blend_eff) * crop.astype(np.float32)
        # v2.4.1: shrink back if small-face 2x pre-upscale was applied
        orig_h = cy2 - cy1
        orig_w = cx2 - cx1
        if fused.shape[0] != orig_h or fused.shape[1] != orig_w:
            fused = cv2.resize(fused, (orig_w, orig_h), interpolation=cv2.INTER_LANCZOS4)
            m = cv2.resize(m, (orig_w, orig_h), interpolation=cv2.INTER_LANCZOS4)
            if m.ndim == 2:
                m = m[..., None]
            crop = cv2.resize(crop, (orig_w, orig_h), interpolation=cv2.INTER_LANCZOS4)
        out[cy1:cy2, cx1:cx2] = (m * fused + (1.0 - m) * crop.astype(np.float32)).astype(np.uint8)
    return out


def _map_det_backend(raw):
    """把界面选项映射为内部 backend 字符串。"""
    mapping = {
        "Auto": "auto",
        "NPU Offload": "NPU",
        "GPU1 (YOLOv8)": "GPU1",
    }
    return mapping.get(raw, "auto")


def _face_restore_frames(out_tensor, mode, det_conf, blend, fidelity=0.75, temporal=0.5, det_backend="auto"):
    """Apply face restoration to an SR tensor [n,H,W,3] float 0-1 (CPU).

    v2.2.0: multi-scale detection (1280 then 1920 re-scan on frames with
    only tiny / no detections) to catch distant small faces that the single
    1280 pass misses.

    v2.3.2: anti-ghosting — reduced small-face restoration aggressiveness to
    eliminate frame-to-face ghosting/flicker. Root cause: small-face preset
    forced blend=0.80 + fidelity=0.40, and per-frame adaptive logic further
    dropped small-face fidelity to 0.25, causing massive inter-frame variation.
    Fix: small-face preset blend cap 0.80->0.45, fidelity floor 0.40->0.75;
    per-frame small-face strength cap 0.99->0.85, fidelity drop -0.45->-0.15.
    v2.3.1: temporal stability — face boxes are EMA-smoothed across frames
    (IOU-tracked, alpha=0.70, 1-frame persistence). Frame-to-frame result
    blending removed (caused ghosting on moving faces).
    v2.7.0 (对标 HitPaw portrait_restore 时空对齐):
      - 跟踪增强: IoU 断裂时用中心距离+尺寸比 gating 续链(快速移动不断链);
      - 参数时域平滑: 每条轨迹的 blend_eff/fid_eff 做跨帧 EMA (temporal=当前帧
        权重, 0 关闭)。框抖动不再直接造成修复强度逐帧跳变, 消除强度闪烁,
        同时保持逐帧像素级恢复(不混合结果像素, 规避鬼影)。

    v2.9.0: NPU 人脸检测卸载 —— det_backend 支持 auto/NPU/GPU1，
    auto 模式优先用 NPU SCRFD（Intel AI Boost），NPU 不可用回退到 GPU1 YOLOv8，
    显著降低 GPU1 负担（人脸检测从 RTX 5090 转移到 NPU）。

    Returns (out_tensor, total_faces_detected)."""
    if mode == "Off" or not _HAS_CV2 or not torch.cuda.is_available():
        return out_tensor, 0

    # ---- 确定人脸检测后端 ----
    use_npu = False
    npu_fallback_msg = ""
    if det_backend in ("NPU", "auto"):
        if _npu_detector_available():
            use_npu = True
            print(f"[BSAI-H3] face detection: NPU SCRFD (Intel AI Boost offload, freeing GPU1)")
        elif det_backend == "NPU":
            npu_fallback_msg = "NPU unavailable, falling back to GPU1 YOLOv8"
            print(f"[BSAI-H3] {npu_fallback_msg}")

    if not use_npu:
        try:
            det, sess = _face_models(mode)
        except Exception as e:
            print(f"[BSAI-H3] face restore unavailable ({e}); skipping")
            return out_tensor, 0
    else:
        # NPU 模式下只需加载修复模型（检测走 NPU）
        try:
            _, sess = _face_models(mode)
        except Exception as e:
            print(f"[BSAI-H3] face restore model unavailable ({e}); skipping")
            return out_tensor, 0
    n = out_tensor.shape[0]
    # ---- Phase 1: detect faces in ALL frames first ----
    all_boxes = []
    if use_npu:
        # NPU 人脸检测：逐帧调用（SCRFD 速度快，逐帧完全够用）
        H = W = 0
        for s in range(n):
            frame = (out_tensor[s].clamp(0, 1).numpy() * 255.0).astype(np.uint8)
            if s == 0:
                H, W = frame.shape[:2]  # 记录帧尺寸（供 Phase 2 使用，同视频帧尺寸一致）
            # NPU 客户端期望 BGR 格式
            frame_bgr = frame[:, :, ::-1].copy() if frame.shape[2] == 3 else frame
            faces = _npu_detect_faces_batch([frame_bgr], det_conf=det_conf)
            if faces is not None and len(faces) > 0:
                boxes = faces[0]
            else:
                # NPU 失败，回退到 GPU1 YOLOv8（仅当 auto 模式）
                if det_backend == "auto":
                    print("[BSAI-H3] NPU detection failed, falling back to GPU1 YOLOv8")
                    use_npu = False
                    all_boxes = []  # 清空部分结果，GPU1 路径从头重新检测
                    try:
                        det, _ = _face_models(mode)
                    except Exception:
                        pass
                    break
                boxes = np.zeros((0, 4), dtype=np.float32)
            # 宽高比过滤（与 GPU1 路径一致，排除明显非人脸的检测）
            if len(boxes) > 0:
                keep_mask = np.ones(len(boxes), dtype=bool)
                for bi, b in enumerate(boxes):
                    x1, y1, x2, y2 = b
                    bw, bh = max(x2 - x1, 1.0), max(y2 - y1, 1.0)
                    ratio = bw / bh
                    if ratio < 0.55 or ratio > 1.65:
                        keep_mask[bi] = False
                if not keep_mask.all():
                    boxes = boxes[keep_mask]
            all_boxes.append(boxes)

    # det_bs = batch size for both detection (GPU1) and restoration phases.
    # Must be defined regardless of backend — Phase 3 restoration loop uses it.
    det_bs = min(8, n)

    if not use_npu:
        for s in range(0, n, det_bs):
            seg = out_tensor[s:s + det_bs]
            frames = (seg.clamp(0, 1).numpy() * 255.0).astype(np.uint8)
            res = det.predict([frames[i] for i in range(len(frames))],
                              conf=det_conf, imgsz=1280, verbose=False)
            for i in range(len(frames)):
                boxes = res[i].boxes.xyxy.cpu().numpy() if (res[i].boxes is not None) else np.zeros((0, 4))
                H, W = frames[i].shape[:2]
                frame_area = float(H * W)
                has_large = any(((b[2]-b[0])*(b[3]-b[1]) / frame_area) >= 0.03 for b in boxes) if len(boxes) else False
                if not has_large and H * W > 500_000:
                    res2 = det.predict(frames[i], conf=max(0.15, det_conf * 0.6),
                                        imgsz=1920, verbose=False)
                    boxes2 = res2[0].boxes.xyxy.cpu().numpy() if (res2[0].boxes is not None) else np.zeros((0, 4))
                    if len(boxes2):
                        if len(boxes) == 0:
                            boxes = boxes2
                        else:
                            keep = []
                            for b2 in boxes2:
                                x1, y1, x2, y2 = b2
                                area2 = (x2-x1)*(y2-y1)
                                overlap = False
                                for b1 in boxes:
                                    ix1 = max(x1, b1[0]); iy1 = max(y1, b1[1])
                                    ix2 = min(x2, b1[2]); iy2 = min(y2, b1[3])
                                    if ix2 > ix1 and iy2 > iy1:
                                        inter = (ix2-ix1)*(iy2-iy1)
                                        if inter / max(area2, 1) > 0.5:
                                            overlap = True; break
                                if not overlap:
                                    keep.append(b2)
                            if keep:
                                boxes = np.vstack([boxes, np.array(keep)])
                # --- aspect-ratio filter: reject obviously non-face boxes ---
                # Real faces are roughly square (typical 0.7~1.4 w/h ratio).
                # Extremely tall/wide detections (e.g. arm, torso, whole body)
                # are almost always false positives that cause ghosting/halos.
                if len(boxes) > 0:
                    keep_mask = np.ones(len(boxes), dtype=bool)
                    for bi, b in enumerate(boxes):
                        x1, y1, x2, y2 = b
                        bw, bh = max(x2 - x1, 1.0), max(y2 - y1, 1.0)
                        ratio = bw / bh
                        # Allow 0.55 ~ 1.65 (generous: covers tilted faces and
                        # some side profiles). Anything outside is almost certainly
                        # not a face and will cause artifacts when restored.
                        if ratio < 0.55 or ratio > 1.65:
                            keep_mask[bi] = False
                    if not keep_mask.all():
                        boxes = boxes[keep_mask]
                all_boxes.append(boxes)

    # ---- Phase 2: temporal EMA smoothing of face boxes + per-track params ----
    # v2.7.0: ① 匹配增强(IoU + 中心距离续链) ② 每条轨迹的修复参数
    # (blend_eff/fid_eff) 跨帧 EMA —— 消除检测框抖动造成的修复强度逐帧跳变。
    EMA_ALPHA = 0.70  # 70% current + 30% prev: stable but responsive (less lag)
    P_ALPHA = 0.0 if temporal <= 0 else float(temporal)  # 参数平滑的“当前帧权重”
    smoothed_boxes = []
    track_params = []   # per frame: list of (blend_eff, fid_eff), 与 smoothed boxes 对齐
    prev_boxes = np.zeros((0, 4))
    prev_params = []
    miss_count = 0
    for fi in range(n):
        cur = all_boxes[fi]
        if len(cur) == 0:
            # Only persist for 1 frame on missed detection (avoid ghosting on fast motion)
            if len(prev_boxes) > 0 and miss_count < 1:
                smoothed_boxes.append(prev_boxes.copy())
                track_params.append([p[:] for p in prev_params])
                miss_count += 1
            else:
                smoothed_boxes.append(np.zeros((0, 4)))
                track_params.append([])
                prev_boxes = np.zeros((0, 4))
                prev_params = []
                miss_count = 0
            continue
        miss_count = 0
        if len(prev_boxes) == 0:
            smoothed_boxes.append(cur.copy())
            frame_ps = []
            for b in cur:
                r = ((b[2]-b[0])*(b[3]-b[1])) / float(H * W)
                _, _, c_be, c_fe = _face_param_estimate(r, mode, blend, fidelity)
                frame_ps.append((c_be, c_fe))
            track_params.append(frame_ps)
            prev_boxes = cur.copy()
            prev_params = [p[:] for p in frame_ps]
            continue
        smoothed = cur.copy()
        cur_params = []
        for ci in range(len(cur)):
            b = cur[ci]
            pi, kind = _face_box_match(b, prev_boxes)
            r = ((b[2]-b[0])*(b[3]-b[1])) / float(H * W)
            _, _, c_be, c_fe = _face_param_estimate(r, mode, blend, fidelity)
            if pi >= 0 and kind == "iou":
                smoothed[ci] = EMA_ALPHA * b + (1.0 - EMA_ALPHA) * prev_boxes[pi]
                if P_ALPHA > 0:
                    p_be, p_fe = prev_params[pi]
                    cur_params.append((P_ALPHA * c_be + (1.0 - P_ALPHA) * p_be,
                                       P_ALPHA * c_fe + (1.0 - P_ALPHA) * p_fe))
                else:
                    cur_params.append((c_be, c_fe))
            elif pi >= 0:  # dist-gate 续链: 不 EMA 混合框(避免拖影), 仅平滑参数
                smoothed[ci] = b
                if P_ALPHA > 0:
                    p_be, p_fe = prev_params[pi]
                    cur_params.append((P_ALPHA * c_be + (1.0 - P_ALPHA) * p_be,
                                       P_ALPHA * c_fe + (1.0 - P_ALPHA) * p_fe))
                else:
                    cur_params.append((c_be, c_fe))
            else:  # 新轨迹
                cur_params.append((c_be, c_fe))
        smoothed_boxes.append(smoothed)
        track_params.append(cur_params)
        prev_boxes = smoothed.copy()
        prev_params = [p[:] for p in cur_params]

    # ---- Phase 3: restore faces with EMA-smoothed boxes ----
    # NOTE: frame-to-frame result blending is intentionally NOT done here —
    # blending 15% of the previous frame's restored face causes ghosting/
    # double-image artifacts when the face moves. Box EMA smoothing alone
    # (Phase 2) is sufficient to eliminate detection flicker without ghosting.
    chunks = []
    total = 0
    for s in range(0, n, det_bs):
        seg = out_tensor[s:s + det_bs]
        frames = (seg.clamp(0, 1).numpy() * 255.0).astype(np.uint8)
        for i in range(len(frames)):
            fi = s + i
            boxes = smoothed_boxes[fi]
            if len(boxes):
                total += len(boxes)
                params = track_params[fi]
                for j, b in enumerate(boxes):
                    p_be = params[j][0] if j < len(params) else None
                    p_fe = params[j][1] if j < len(params) else None
                    frames[i] = _restore_faces_frame(
                        frames[i], [b], sess, mode, blend, fidelity,
                        blend_eff_override=p_be, fid_eff_override=p_fe)
        chunks.append(torch.from_numpy(frames).float() / 255.0)
    return torch.cat(chunks, dim=0), total


# ---------------------------------------------------------------------------
# Unified third-party engine wrappers (FlashVSR / SeedVR2 / NVIDIA RTX)
# Each keeps its own model weights path unchanged; loaded lazily so the
# plugin still imports fine if any engine is missing.
# ---------------------------------------------------------------------------
def _load_plugin_package(plugin_dir, pkg_name):
    """Load a ComfyUI custom_nodes plugin as a package (supports relative imports).
    No explicit 'plugin not installed' error — if the plugin is missing the subsequent
    import raises naturally. We only proactively error on missing model weights."""
    import importlib.util
    if pkg_name not in sys.modules:
        init_path = os.path.join(plugin_dir, "__init__.py")
        spec = importlib.util.spec_from_file_location(
            pkg_name, init_path if os.path.exists(init_path) else os.path.join(plugin_dir, "nodes.py"),
            submodule_search_locations=[plugin_dir])
        pkg = importlib.util.module_from_spec(spec)
        sys.modules[pkg_name] = pkg
        spec.loader.exec_module(pkg)
    return sys.modules[pkg_name]


def _flashvsr_upscale(frames, scale, seed=42, anti_ghost=0.4, local_range=5):
    """FlashVSR-v1.1 diffusion video SR. Weights: ComfyUI/models/FlashVSR-v1.1/ (unchanged).

    anti_ghost (0.0~1.0): blend FlashVSR output with a high-quality bicubic
        upscale of the original LR input. Higher = fewer temporal-attention
        ghost artifacts (e.g. overlapping faces from neighbouring frames),
        at the cost of less generative detail. 0.0 = pure FlashVSR.
    local_range (int): temporal attention window size. Lower = less
        inter-frame mixing = less ghosting, but potentially less temporal
        coherence. Default 7 (was 11).
    """
    import importlib
    import torch.nn.functional as F
    model_dir = os.path.join(folder_paths.models_dir, "FlashVSR-v1.1")
    required = ["diffusion_pytorch_model_streaming_dmd.safetensors", "Wan2.1_VAE.pth",
                "LQ_proj_in.ckpt", "TCDecoder.ckpt"]
    missing = [f for f in required if not os.path.isfile(os.path.join(model_dir, f))]
    if missing:
        raise RuntimeError(
            "FlashVSR-v1.1 model weights missing:\n"
            f"  Missing: {', '.join(missing)}\n"
            "  Download: https://huggingface.co/JunhaoZhuang/FlashVSR\n"
            f"  Place in: {model_dir}\n"
            f"  Required: {', '.join(required)}"
        )
    flash_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "flashvsr_vendor")
    _load_plugin_package(flash_dir, "_bsai_flashvsr")
    nodes_mod = importlib.import_module("_bsai_flashvsr.nodes")
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    # VRAM cleanup before FlashVSR (H3 may still be resident; DiT+TCDecoder need ~16GB)
    try:
        import gc; gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache(); torch.cuda.ipc_collect(); torch.cuda.synchronize()
    except Exception:
        pass
    pipe = nodes_mod.init_pipeline("FlashVSR-v1.1", "tiny", dev, torch.bfloat16)
    s = max(2, min(4, int(round(float(scale)))))
    # VRAM-optimized: unload_dit=True, tile_size=128 (was 256), lower sparse/kv ratios
    # v2.x fix: local_range reduced 11->7->5 to reduce temporal-attention ghosting
    # (overlapping faces / body silhouettes from neighbouring frames on motion).
    out = nodes_mod.flashvsr(pipe, frames, s, True, True, True, 128, 16, True, 1.5, 2.0,
                             int(local_range), seed, True)
    if out.is_cuda:
        out = out.cpu()
    out = out.float().clamp(0, 1)

    # --- anti-ghost blend (structure / texture decomposition) ---
    import time as _t
    _t0 = _t.time()
    print(f"[BSAI-H3-upscale] FlashVSR done, output: {out.shape[2]}x{out.shape[1]}x{out.shape[0]}f, anti-ghost blending...")
    # FlashVSR's temporal attention leaks structural content from neighbouring
    # frames when there is motion (body silhouettes, head turns → multi-face
    # ghost).  A uniform alpha blend suppresses ghosts but also washes out
    # fine texture detail.
    #
    # Instead we decompose both images into two frequency bands:
    #   structure = large shapes / contours (where ghosts live)
    #   detail    = fine texture / micro-detail (where FlashVSR adds value)
    #
    # We blend the structure band STRONGLY with the LR upscale (perfect
    # structural fidelity, no ghosts) and the detail band only lightly
    # (preserve most of FlashVSR's texture enhancement).  This gives far
    # better ghost suppression per unit of detail loss than a uniform blend.
    if anti_ghost > 1e-4 and out.shape[0] > 0:
        t_h, t_w = out.shape[1], out.shape[2]
        lr_up = F.interpolate(
            frames.permute(0, 3, 1, 2),
            size=(t_h, t_w),
            mode="bicubic",
            align_corners=False,
            antialias=True,
        ).permute(0, 2, 3, 1).clamp(0, 1)

        strength = float(anti_ghost)
        # Structure blend weight: full strength on large shapes
        struct_w = strength
        # Detail blend weight: much lighter — keep FlashVSR texture
        detail_w = strength * 0.25

        # Structure kernel size ~ 3% of image height (captures body-scale
        # shapes while leaving fine texture in the detail band).
        k = max(5, int(round(t_h * 0.03)))
        if k % 2 == 0:
            k += 1
        sigma = k / 3.0

        # Compute structure via separable Gaussian blur on GPU in chunks
        # (all 124 frames at once = ~50GB VRAM, OOM; chunk 20 frames = ~8GB).
        out_chw = out.permute(0, 3, 1, 2).contiguous()   # (T, C, H, W) on CPU
        lr_chw = lr_up.permute(0, 3, 1, 2).contiguous()

        coords = torch.arange(k, dtype=torch.float32) - (k - 1.0) / 2.0
        gauss_1d = torch.exp(-(coords ** 2) / (2.0 * sigma ** 2))
        gauss_1d = gauss_1d / gauss_1d.sum()
        C = out_chw.shape[1]
        T = out_chw.shape[0]
        gpu_dev = "cuda:0" if torch.cuda.is_available() else "cpu"
        if gpu_dev != "cpu":
            import gc as _gc3; _gc3.collect(); torch.cuda.empty_cache()
        k_h = gauss_1d.view(1, 1, 1, k).repeat(C, 1, 1, 1).to(gpu_dev)
        k_v = gauss_1d.view(1, 1, k, 1).repeat(C, 1, 1, 1).to(gpu_dev)
        pad_h = (0, 0, k // 2, k // 2)
        pad_v = (k // 2, k // 2, 0, 0)

        def _gauss_blur_sep(x):
            x = F.pad(x, pad_h, mode="reflect")
            x = F.conv2d(x, k_h, groups=C)
            x = F.pad(x, pad_v, mode="reflect")
            x = F.conv2d(x, k_v, groups=C)
            return x

        CHUNK = 20
        out_parts = []
        for lo in range(0, T, CHUNK):
            hi = min(lo + CHUNK, T)
            o_chunk = out_chw[lo:hi].to(gpu_dev)
            l_chunk = lr_chw[lo:hi].to(gpu_dev)
            o_struct = _gauss_blur_sep(o_chunk)
            l_struct = _gauss_blur_sep(l_chunk)
            o_detail = o_chunk - o_struct
            l_detail = l_chunk - l_struct
            m_struct = torch.lerp(o_struct, l_struct, struct_w)
            m_detail = torch.lerp(o_detail, l_detail, detail_w)
            result = (m_struct + m_detail).clamp(0, 1).cpu()
            out_parts.append(result)
            del o_chunk, l_chunk, o_struct, l_struct, o_detail, l_detail, m_struct, m_detail, result
            if gpu_dev != "cpu":
                torch.cuda.empty_cache()
            print(f"[BSAI-H3-upscale] anti-ghost chunk {lo}-{hi}/{T}", flush=True)

        out_chw = torch.cat(out_parts, dim=0)
        out = out_chw.permute(0, 2, 3, 1).contiguous()

    print(f"[BSAI-H3-upscale] anti-ghost done in {_t.time()-_t0:.1f}s")
    return out


def _seedvr2_upscale(frames, scale, seed=42):
    """SeedVR2 7B diffusion video SR. Weights: ComfyUI/models/SEEDVR2/ (unchanged)."""
    import importlib
    model_dir = os.path.join(folder_paths.models_dir, "SEEDVR2")
    dit_file = "seedvr2_ema_7b_fp8_e4m3fn_mixed_block35_fp16.safetensors"
    vae_file = "ema_vae_fp16.safetensors"
    missing = [f for f in [dit_file, vae_file] if not os.path.isfile(os.path.join(model_dir, f))]
    if missing:
        raise RuntimeError(
            "SeedVR2 weights missing:\n"
            f"  Missing: {', '.join(missing)}\n"
            "  Download: https://huggingface.co/ByteDance/SeedVR2-7B (or a community mirror)\n"
            f"  Place in: {model_dir}\n"
            f"  Required: {dit_file}, {vae_file}"
        )
    seed_dir = os.path.join(folder_paths.base_path, "custom_nodes", "ComfyUI-SeedVR2_VideoUpscaler")
    _load_plugin_package(seed_dir, "_bsai_seedvr2")
    up_mod = importlib.import_module("_bsai_seedvr2.src.interfaces.video_upscaler")
    SeedVR2VideoUpscaler = up_mod.SeedVR2VideoUpscaler
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    dit = {
        "model": dit_file,
        "device": dev, "offload_device": "none", "cache_model": False,
        "blocks_to_swap": 0, "swap_io_components": False, "attention_mode": "sdpa",
        "torch_compile_args": None, "node_id": "bsai_unified",
    }
    vae = {
        "model": vae_file,
        "device": dev, "offload_device": "none", "cache_model": False,
        "encode_tiled": True, "encode_tile_size": 256, "encode_tile_overlap": 32,
        "decode_tiled": True, "decode_tile_size": 256, "decode_tile_overlap": 32,
        "tile_debug": False, "torch_compile_args": None, "node_id": "bsai_unified",
    }
    h, w = frames.shape[1], frames.shape[2]
    target_res = int(round(min(h, w) * float(scale)))
    target_res = max(16, target_res - target_res % 2)
    # Aggressive VRAM cleanup before SeedVR2 (7B DiT + VAE need ~18GB)
    try:
        import gc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
            torch.cuda.synchronize()
    except Exception:
        pass
    result = SeedVR2VideoUpscaler.execute(
        image=frames, dit=dit, vae=vae, seed=seed,
        resolution=target_res, max_resolution=0, batch_size=2,
        uniform_batch_size=False, temporal_overlap=0, prepend_frames=0,
        color_correction="lab", input_noise_scale=0.0, latent_noise_scale=0.0,
        offload_device="cpu", enable_debug=False,
    )
    out = result
    if hasattr(result, "result"):  # comfy_api NodeOutput: .result == args tuple
        args = result.result
        out = args[0] if isinstance(args, (tuple, list)) and len(args) > 0 else args
    elif isinstance(result, (tuple, list)) and len(result) > 0:
        out = result[0]
    if hasattr(out, "result"):
        out = out.result
    if torch.is_tensor(out):
        if out.is_cuda:
            out = out.cpu()
        if out.dtype != torch.float32:
            out = out.float()
        return out.clamp(0, 1)
    return frames


def _seedvr2_native_upscale(frames, scale, seed=42, steps=8, cfg=1.0,
                            sampler_name="euler", scheduler="normal",
                            color_correction="lab"):
    """SeedVR2 7B INT8 —— ComfyUI 原生链（NaDiT + 官方量化加载）。

    针对 ComfyUI 官方转换的 INT8 量化权重（models/diffusion_models/ 下，
    如 seedvr2_7b_int8_convrot.safetensors）：numz 插件（自定义 NaDiT
    加载器）无法读取其 comfy_quant / weight_scale 量化层（strict=False
    会静默丢弃 288 层权重、输出垃圾），故本路径改用 ComfyUI 原生加载链：
      comfy.sd.load_diffusion_model -> 自动识别 seedvr2 + 反量化 INT8
      comfy.sd.VAE                  -> 自动识别 SeedVR2 VAE
      采样走 comfy.sample.sample（官方 KSampler 流程）
    推理流程 1:1 对齐 ComfyUI 官方节点 comfy_extras/nodes_seedvr.py：
      pad(16) + 补帧(4n+1) -> VAE encode -> conditioning -> sample -> decode
      -> 颜色校正 + 对齐裁回目标分辨率。

    权重自动查找（多路径，任一命中即用）：
      DIT: models/diffusion_models/seedvr2_7b_int8_convrot.safetensors (INT8, 优先)
           -> diffusion_models/ 下其它 seedvr2_*.safetensors
           -> models/SEEDVR2/seedvr2_ema_7b_*.safetensors (官方 fp8/fp16, 原生亦可载)
      VAE: models/SEEDVR2/ema_vae_fp16.safetensors
           -> models/vae/seedvr2_ema_vae_fp16.safetensors
           -> models/vae/ema_vae_fp16.safetensors
    """
    import comfy.sd, comfy.sample, comfy.utils
    try:
        import comfy_extras.nodes_seedvr as _ns
    except Exception as _e:
        _ns = None
    if _ns is None:
        raise RuntimeError(
            "SeedVR2 native node unavailable: make sure this ComfyUI build ships comfy_extras/nodes_seedvr.py\n"
            f" (error: {_e})")

    models_dir = folder_paths.models_dir
    diffusion_dir = os.path.join(models_dir, "diffusion_models")
    seedvr_dir = os.path.join(models_dir, "SEEDVR2")
    vae_dir = os.path.join(models_dir, "vae")

    def _scan(d):
        try:
            return sorted(f for f in os.listdir(d)
                          if f.startswith("seedvr2") and f.endswith(".safetensors"))
        except OSError:
            return []

    # ---- DIT 权重自动查找（INT8 convrot 优先） ----
    cand_dit = [os.path.join(diffusion_dir, "seedvr2_7b_int8_convrot.safetensors")]
    for d in (diffusion_dir, seedvr_dir):
        for fn in _scan(d):
            p = os.path.join(d, fn)
            if p not in cand_dit:
                cand_dit.append(p)
    dit_path = next((p for p in cand_dit if os.path.isfile(p)), None)
    if dit_path is None:
        raise RuntimeError(
            "SeedVR2 INT8 weights missing:\n"
            "  Searched:\n    " + "\n    ".join(cand_dit) + "\n"
            "  Download: https://huggingface.co/Comfy-Org/SeedVR2_comfyui_repackaged\n"
            "  (or use existing fp8/fp16 weights: seedvr2_ema_7b_fp8_e4m3fn_mixed_block35_fp16.safetensors)")

    # ---- VAE 权重自动查找（SEEDVR2 -> vae） ----
    cand_vae = [
        os.path.join(seedvr_dir, "ema_vae_fp16.safetensors"),
        os.path.join(vae_dir, "seedvr2_ema_vae_fp16.safetensors"),
        os.path.join(vae_dir, "ema_vae_fp16.safetensors"),
    ]
    vae_path = next((p for p in cand_vae if os.path.isfile(p)), None)
    if vae_path is None:
        raise RuntimeError(
            "SeedVR2 VAE missing:\n"
            "  Searched:\n    " + "\n    ".join(cand_vae) + "\n"
            "  Download: https://huggingface.co/numz/SeedVR2_comfyUI (ema_vae_fp16.safetensors)")

    # Aggressive VRAM cleanup before 7B DiT + VAE (~18GB)
    try:
        import gc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
            torch.cuda.synchronize()
    except Exception:
        pass

    # ---- 加载（原生链自动识别 + INT8 反量化） ----
    model = comfy.sd.load_diffusion_model(dit_path)
    vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(vae_path))
    vae.patcher.cached_patcher_init = (comfy.sd.load_vae_patcher, (vae_path, None, None))

    # ---- 目标分辨率（偶数对齐） ----
    h0, w0 = frames.shape[1], frames.shape[2]
    th = max(16, int(round(h0 * float(scale))) - int(round(h0 * float(scale))) % 2)
    tw = max(16, int(round(w0 * float(scale))) - int(round(w0 * float(scale))) % 2)

    # ---- 双三次放大到目标分辨率（模型输入 + 颜色参考） ----
    if isinstance(frames, np.ndarray):
        frames_t = torch.from_numpy(frames).to(torch.float32)
    else:
        frames_t = frames.float()
    was_4d = frames_t.ndim == 4
    if was_4d:
        frames_t = frames_t.unsqueeze(0)                  # (1,T,H,W,C)
    bt, t, h, w, c = frames_t.shape
    ref = F.interpolate(
        frames_t.permute(0, 1, 4, 2, 3).reshape(-1, c, h, w),
        size=(th, tw), mode="bicubic", align_corners=False,
    ).reshape(bt, t, c, th, tw).permute(0, 1, 3, 4, 2).contiguous()   # (1,T,th,tw,C)

    # ---- 预处理（pad 16 + 补帧 4n+1，官方 SeedVR2Preprocess） ----
    padded = _ns._seedvr2_pad(ref[0], min(th, tw), "BSAI_SeedVR2Int8")[0]  # (1,T',H',W',C)

    # ---- VAE encode（显式 256 tile，seedvr 专用 tiled_vae，显存可控） ----
    # no_grad：seedvr tiled_vae 内含 inplace 混合（tile_out.mul_），
    # autograd 追踪下会报 AliasBackward0 视图错误，推理阶段无需梯度。
    with torch.no_grad():
        latent = vae.encode_tiled(padded, tile_x=256, tile_y=256, overlap=32)

    # ---- conditioning（官方 SeedVR2Conditioning 逻辑） ----
    cond_latent = latent.movedim(1, -1).contiguous()                  # (1,T,H,W,16)
    mask = cond_latent.new_ones(cond_latent.shape[:-1] + (1,))
    condition = torch.cat((cond_latent, mask), dim=-1).movedim(-1, 1)  # (1,17,T,H,W)
    dm = model.model.diffusion_model
    positive = [[dm.positive_conditioning.unsqueeze(0), {"condition": condition}]]
    negative = [[dm.negative_conditioning.unsqueeze(0), {"condition": condition}]]

    # ---- 采样（官方 KSampler 流程） ----
    noise = comfy.sample.prepare_noise(latent, seed)
    out_latent = comfy.sample.sample(
        model, noise, steps, cfg, sampler_name, scheduler,
        positive, negative, latent, denoise=1.0, seed=seed,
    )

    # ---- 采样完成：卸载 7B DiT，给 VAE decode 腾出显存 ----
    # （否则 decode 整张 OOM 后 ComfyUI 会回退到 32x32 微型 tile，慢到分钟级）
    try:
        model_management.unload_all_models()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass

    # ---- VAE decode（显式 256 tile，seedvr 专用 tiled_vae，显存可控） ----
    with torch.no_grad():
        decoded = vae.decode_tiled(out_latent, tile_x=256, tile_y=256, overlap=32)

    # ---- 后处理（官方 SeedVR2PostProcessing：颜色校正 + 对齐裁回） ----
    out = _ns.SeedVR2PostProcessing.execute(decoded, ref, color_correction)[0]
    if out.ndim == 5:
        out = out[0]
    out = out.float().clamp(0, 1)

    # ---- 释放 ~18GB 显存给后续节点 ----
    try:
        model_management.unload_all_models()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
    return out


# --------------------------------------------------------------------------
# RelayVSR (one-step Wan video SR) —— 移植自 RelayVSR / LightX2V RelayVSR_X2，
# 走 ComfyUI 原生链路（comfy.ldm.wan.model_vsr），不再依赖外部 RelayVSR 节点包：
#   Wan 主干（关键帧，每 15 帧一张）+ KSampler 1 步 euler/simple 出关键帧 latent
#   → RelayVSR Flash 解码器（在 ComfyUI 里注册成 VAE）逐帧还原全部帧像素。
# 权重按倍率配对，靠 safetensors metadata 的 format 字段识别（与文件名无关）：
#   wan   x2: relayvsr-wan-x2-v1   x4: refvsr-wan-v1
#   flash x2: relayvsr-flash-x2-v1 x4: refvsr-flash-v1
# 默认目录（folder_paths 自动发现，加新权重后重启 ComfyUI 即可）：
#   models/diffusion_models/RelayVSR/relayvsr_x4_int8_convrot.safetensors
#   models/diffusion_models/RelayVSR/relayvsr_x2_lightx2v_int8_convrot.safetensors
#   models/vae/relayvsr VAE/relayvsr_flash_vae_x4_fp32.safetensors
#   models/vae/relayvsr VAE/relayvsr_flash_vae_x2_fp32.safetensors
_RELAY_WAN_FORMATS = {"relayvsr-wan-x2-v1": 2, "refvsr-wan-v1": 4}
_RELAY_FLASH_FORMATS = {"relayvsr-flash-x2-v1": 2, "refvsr-flash-v1": 4}
_relay_scan_cache = {}
_relay_model_cache = {}
_relay_vae_cache = {}


def _relay_meta(path):
    """只读 safetensors header 的 metadata（不加载权重，毫秒级）。"""
    try:
        from safetensors import safe_open
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            return dict(handle.metadata() or {})
    except Exception:
        return {}


def _relay_scan_weights():
    """扫描 diffusion_models / vae 下的 RelayVSR 权重，按原生倍率归类。"""
    if _relay_scan_cache:
        return _relay_scan_cache
    found = {"wan": {}, "flash": {}}
    for kind, folder in (("wan", "diffusion_models"), ("flash", "vae")):
        try:
            names = folder_paths.get_filename_list(folder)
        except Exception:
            names = []
        table = _RELAY_WAN_FORMATS if kind == "wan" else _RELAY_FLASH_FORMATS
        for name in names:
            low = name.lower()
            if "relayvsr" not in low and "refvsr" not in low:
                continue
            path = folder_paths.get_full_path(folder, name)
            if not path or not os.path.isfile(path):
                continue
            scale = table.get(_relay_meta(path).get("format"))
            if scale is None:
                continue
            found[kind].setdefault(scale, path)
    _relay_scan_cache.update(found)
    return _relay_scan_cache


def _relay_pick_weights(scale, prefer="Auto (by scale)"):
    """按请求倍率/手动偏好挑一组已配对的 (Wan 主干, Flash 解码器, 原生倍率)。"""
    pool = _relay_scan_weights()
    prefer_low = str(prefer or "").strip().lower()
    if prefer_low.startswith("x2"):
        order = [2, 4]
    elif prefer_low.startswith("x4"):
        order = [4, 2]
    else:
        order = [4, 2] if float(scale) >= 3.0 else [2, 4]
    for candidate in order:
        wan = pool["wan"].get(candidate)
        flash = pool["flash"].get(candidate)
        if wan and flash:
            return wan, flash, candidate
    raise RuntimeError(
        "RelayVSR weights are missing: put the Wan trunk in models/diffusion_models/RelayVSR/ "
        "and the Flash decoder in models/vae/. x2 needs relayvsr-wan-x2-v1 + relayvsr-flash-x2-v1, "
        "x4 needs refvsr-wan-v1 + refvsr-flash-v1."
    )


def _relay_load_model(wan_path):
    """加载 RelayVSR Wan 主干（int8 convrot 量化由 ComfyUI 原生 ops 自动接管）。"""
    key = (wan_path, os.path.getmtime(wan_path))
    cached = _relay_model_cache.get("entry")
    if cached and cached[0] == key:
        return cached[1]
    import comfy.sd
    print(f"[BSAI-H3-upscale] RelayVSR: loading Wan trunk {os.path.basename(wan_path)}", flush=True)
    model = comfy.sd.load_diffusion_model(wan_path)
    _relay_model_cache["entry"] = (key, model)
    return model


def _relay_load_vae(flash_path):
    """加载 RelayVSR Flash 解码器（在 ComfyUI 里以 VAE 形式注册）。"""
    key = (flash_path, os.path.getmtime(flash_path))
    cached = _relay_vae_cache.get("entry")
    if cached and cached[0] == key:
        return cached[1]
    import comfy.sd
    import comfy.utils
    print(f"[BSAI-H3-upscale] RelayVSR: loading Flash decoder {os.path.basename(flash_path)}", flush=True)
    sd, metadata = comfy.utils.load_torch_file(flash_path, return_metadata=True)
    vae = comfy.sd.VAE(sd=sd, metadata=metadata)
    vae.throw_exception_if_invalid()
    _relay_vae_cache["entry"] = (key, vae)
    return vae


# ---------------------------------------------------------------------------
# RelayVSR Flash 解码分段（内存/显存友好，数值等价）
# ---------------------------------------------------------------------------
# Flash 解码器本身就是逐帧流式的：关键帧每 15 帧开一个窗口，而且
# **每个窗口的 history 都在窗口开头重新初始化**（model_vsr.RelayFlash.decode
# 里 history = [None] * depth 写在窗口循环内部）。所以按窗口边界切段解码，
# 和整段一次解码的结果完全一致——不是近似，也不是分块拼接。
#
# 整段一次 decode 的实际代价（288f @ 1920x1088 -> 3840x2176 实测）：
#   1) comfy 的 VAE.decode 先按 (1,3,T,H,W) fp32 预分配整段输出 = 28.8 GB；
#   2) 返回后 .movedim(1,-1) 是非连续视图，节点里再 reshape 又要复制一份 = 28.8 GB；
#      两者叠加 57.6 GB，加上输入帧 7.2 GB 直接越过 63.5 GB 物理内存 -> 页面文件抖动；
#   3) 期间只要一次分配/显存失败，VAE.decode 就回退 tiled —— Flash 解码器不支持 tiled
#      （它必须要 lq_images），这条回退注定失败并把批次卡死在 soft_empty_cache 里。
#
# 分段以后：每段单独解码、单独落盘到最终缓冲，峰值只剩「最终缓冲 + 一段临时」，
# 且每段形状完全一致，CUDA 分配器稳定复用同一批 block，不会累积碎片。
_RELAY_DECODE_SEG_WINDOWS = 4       # 每段窗口数（1 窗口 = 15 像素帧）
_RELAY_DECODE_SEG_MAX_FRAMES = 64   # 单段像素帧上限，超了就继续缩段


def _relay_decode_seg_windows():
    """每段窗口数：环境变量 BSAI_RELAYVSR_DECODE_WINDOWS 可覆盖，非法值忽略。"""
    raw = os.environ.get("BSAI_RELAYVSR_DECODE_WINDOWS", "").strip()
    if raw:
        try:
            val = int(raw)
            if val > 0:
                return val
        except Exception:
            print(f"[BSAI-H3-upscale] RelayVSR: 忽略非法 BSAI_RELAYVSR_DECODE_WINDOWS={raw!r}", flush=True)
    return _RELAY_DECODE_SEG_WINDOWS


@torch.no_grad()
def _relayvsr_decode_seg(vae, x_seg, lq_seg, detail, tmp):
    """解码一个分段，结果写进 tmp（(b,3,n,H,W) 的 CPU 缓冲）。

    这里刻意和 comfy.sd.VAE.decode 的 chunked IO 分支走同一套动作：
    锁设备 -> 暂停 malloc graph 载模型 -> 直接把分帧结果写进预分配缓冲。
    区别只是每次只喂若干个关键帧窗口，峰值内存随段长线性下降。
    """
    fsm = vae.first_stage_model
    xd = x_seg.to(device=vae.device, dtype=vae.vae_dtype)
    memory_used = vae.memory_used_decode(x_seg.shape, vae.vae_dtype)
    with model_management.cuda_device_context(vae.device):
        try:
            import comfy.model_prefetch as _model_prefetch
            pauser = _model_prefetch.pause_malloc_graph()
        except Exception:
            pauser = contextlib.nullcontext()
        with pauser:
            model_management.load_models_gpu([vae.patcher], memory_required=memory_used,
                                             force_full_load=vae.disable_offload)
        fsm.decode(xd, lq_images=lq_seg, output_buffer=tmp, detail=float(detail))


@torch.no_grad()
def _relayvsr_decode_flash(vae, latent, frames, detail=1.0, seg_windows=None):
    """RelayVSR Flash 解码（按关键帧窗口分段，结果与整段解码一致）。

    latent : [1, C, K, h, w]，K = len(relay_keyframes(frames.shape[0]))
    frames : IMAGE [B,H,W,3] 低清像素帧
    detail : Flash 解码细节强度
    返回   : [B, H*native, W*native, 3] 的连续 CPU 张量（等价于 vae.decode 再 movedim）
    """
    def plain():
        # 老路径：整段一次解码（形状、顺序与本函数一致）
        dec = vae.decode(latent, vae_options={"lq_images": frames, "detail": float(detail)})
        return dec.reshape(-1, *dec.shape[-3:])

    fsm = getattr(vae, "first_stage_model", None)
    if fsm is None or not hasattr(fsm, "decode_output_shape") or not hasattr(fsm, "decode"):
        return plain()

    from comfy.ldm.wan.model_vsr import relay_keyframes

    total = int(frames.shape[0])
    keyframes = relay_keyframes(total)
    windows = len(keyframes) - 1
    if windows <= 1 or total < 3:
        return plain()

    seg_w = int(seg_windows or _relay_decode_seg_windows())
    seg_w = max(1, min(seg_w, windows))
    while seg_w > 1 and (keyframes[seg_w] - keyframes[0] + 1) > _RELAY_DECODE_SEG_MAX_FRAMES:
        seg_w -= 1

    out_dtype = vae.vae_output_dtype()
    out_dev = getattr(vae, "output_device", torch.device("cpu"))
    frames_total = keyframes[-1] + 1
    pixels = None

    queue = [(w, min(w + seg_w, windows)) for w in range(0, windows, seg_w)]
    n_plan = len(queue)
    print(f"[BSAI-H3-upscale] RelayVSR flash decode 分段: {total}f -> {n_plan} 段 "
          f"({seg_w} 窗口/段, 关键帧每 {keyframes[1] - keyframes[0]}f)", flush=True)

    t_all = time.time()
    seg_i = 0
    while queue:
        k_lo, k_hi = queue.pop(0)
        f_lo, f_hi = keyframes[k_lo], keyframes[k_hi]
        n_seg_frames = f_hi - f_lo + 1
        x_seg = latent[:, :, k_lo:k_hi + 1]
        lq_seg = frames[f_lo:f_hi + 1]

        shape = fsm.decode_output_shape(x_seg.shape, lq_images=lq_seg)
        if pixels is None:
            # 最终缓冲一次分配：NHWC 连续，后面 reshape 成 IMAGE 是视图，不再复制
            pixels = torch.empty((shape[0], frames_total, shape[3], shape[4], 3),
                                 dtype=out_dtype, device=out_dev)
        tmp = torch.empty((shape[0], 3, n_seg_frames, shape[3], shape[4]),
                          dtype=out_dtype, device=out_dev)

        t0 = time.time()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        try:
            _relayvsr_decode_seg(vae, x_seg, lq_seg, detail, tmp)
        except Exception as e:
            del tmp
            if (k_hi - k_lo) > 1:
                mid = (k_lo + k_hi) // 2
                queue.insert(0, (mid, k_hi))
                queue.insert(0, (k_lo, mid))
                print(f"[BSAI-H3-upscale] RelayVSR 分段 {k_lo}-{k_hi} 失败({type(e).__name__}: {e})，"
                      f"二分为 {k_lo}-{mid} / {mid}-{k_hi} 重试", flush=True)
                # 不在这里调 soft_empty_cache：显存刚 OOM 时这一步最容易把进程卡死
                # （老路径就是死在它上面）。下一段要的块更小，分配器自己会复用。
                continue
            raise

        # 段首那一帧在上一段里是按「上一窗口的末帧」算的，这里重算的值不同：
        # 丢掉重算版，保留原来的，保证接缝和整段解码一模一样。
        drop = 0 if f_lo == 0 else 1
        pixels[:, f_lo + drop:f_hi + 1].copy_(tmp.movedim(1, -1)[:, drop:])
        del tmp

        seg_i += 1
        peak = torch.cuda.max_memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0.0
        print(f"[BSAI-H3-upscale] RelayVSR flash decode 段 {seg_i}/{n_plan}+: "
              f"帧 {f_lo}-{f_hi} ({n_seg_frames}f) {time.time() - t0:.1f}s | 峰值显存 {peak:.1f}GB", flush=True)

    print(f"[BSAI-H3-upscale] RelayVSR flash decode 分段完成: {seg_i} 段 / "
          f"{time.time() - t_all:.1f}s", flush=True)
    return pixels.reshape(-1, *pixels.shape[-3:])


def _relayvsr_upscale(frames, scale, weights="Auto (by scale)", detail=1.0):
    """RelayVSR 一步蒸馏 Wan VSR：关键帧主干 + Flash 逐帧解码（像素进、像素出）。

    frames : IMAGE [B,H,W,3] float32 0..1（ComfyUI 原生 IMAGE）
    scale  : 目标倍率；权重原生倍率与之不同时，解码后 bicubic 精确缩放
    detail : Flash 解码器细节强度（0..1，1 = 完整模型输出，对标官方 VSR Decode）
    返回   : IMAGE [B,H*scale,W*scale,3]，本插件的时域/细节后处理照常叠加
    """
    if frames is None or frames.shape[0] < 1:
        raise ValueError("RelayVSR input is empty")
    wan_path, flash_path, native = _relay_pick_weights(scale, weights)
    model = _relay_load_model(wan_path)
    vae = _relay_load_vae(flash_path)

    import comfy.ldm.wan.model_vsr as _vsr
    import comfy.sample as _sample

    diffusion = model.model.diffusion_model
    height, width = int(frames.shape[1]), int(frames.shape[2])
    frames_n = int(frames.shape[0])
    # 只有关键帧（每 15 帧 + 末帧）走 Wan 主干，其余帧全部由 Flash 解码器还原
    keyframes = _vsr.relay_keyframes(frames_n)
    positive = [[diffusion.positive_conditioning.unsqueeze(0).clone(), {"lq_images": frames[keyframes]}]]
    latent_size = _vsr.relay_latent_size(height, width, diffusion.latent_stride)
    latent = torch.zeros(
        [1, model.model.latent_format.latent_channels, len(keyframes), *latent_size],
        device=model_management.intermediate_device(),
    )
    print(f"[BSAI-H3-upscale] RelayVSR x{native}: {frames_n}f {width}x{height} | keyframes={len(keyframes)} | "
          f"wan={os.path.basename(wan_path)} | flash={os.path.basename(flash_path)}", flush=True)
    t0 = time.time()
    # 官方配方：1 步、cfg 1、euler + simple、denoise 1（蒸馏模型，无 CFG、无 prompt）
    latent_image = _sample.fix_empty_latent_channels(model, latent)
    noise = _sample.prepare_noise(latent_image, 0, None)
    with torch.no_grad():
        sampled = _sample.sample(
            model, noise, 1, 1.0, "euler", "simple", positive, positive, latent_image,
            denoise=1.0, disable_pbar=True, seed=0,
        )
        print(f"[BSAI-H3-upscale] RelayVSR keyframe pass done in {time.time() - t0:.1f}s", flush=True)
        t1 = time.time()
        # 分段解码（关键帧窗口边界切段，数值与整段解码一致；峰值内存随段长下降）
        out = _relayvsr_decode_flash(vae, sampled, frames, detail)
        del sampled
    out = out.detach().float().cpu()
    print(f"[BSAI-H3-upscale] RelayVSR flash decode done in {time.time() - t1:.1f}s -> {out.shape[2]}x{out.shape[1]}", flush=True)

    target_scale = float(scale)
    if abs(target_scale - float(native)) > 1e-3:
        th = int(round(height * target_scale)); tw = int(round(width * target_scale))
        th += th % 2; tw += tw % 2
        out = F.interpolate(out.permute(0, 3, 1, 2), size=(th, tw), mode="bicubic", align_corners=False)
        out = out.permute(0, 2, 3, 1).contiguous()
        print(f"[BSAI-H3-upscale] RelayVSR resized x{native} -> x{target_scale:.2f} ({tw}x{th})", flush=True)
    return out


def _recavsr_engine():
    """Lazy-load the bundled ReCaVSR vendor adapter and return its engine module.

    The module exposes ``model_files()`` / ``default_model()`` / ``upscale_images(...)``,
    matching ``tools/self_test_recavsr.py``. Loaded lazily so the plugin still imports
    cleanly when the ReCaVSR vendor or weights are absent.
    """
    import importlib
    vendor_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "recavsr_vendor")
    _load_plugin_package(vendor_dir, "_bsai_recavsr")
    return importlib.import_module("_bsai_recavsr.engine")


def _recavsr_upscale(frames, scale, model_file=None, color_fix="none", seed=42,
                     kernels="fast", kv_offload=False):
    """ReCaVSR one-step streaming Wan2.2 VSR over an IMAGE batch (pixel in, pixel out).

    frames     : IMAGE [B,H,W,3] float32 0..1
    scale      : target scale (model trained for 4; 2 / 1.5 also documented)
    model_file : transformer file name in models/recavsr; empty/None = auto (int8 ConvRot first)
    color_fix  : none / adain / wavelet (match output colours to the input)
    kernels    : fast (CUDA fused) / exact (reference path)
    kv_offload : keep rolling attention history in RAM to save VRAM
    returns    : IMAGE [B,H*scale,W*scale,3] 0..1; our temporal/detail/face post-processing stacks on top.
    """
    if frames is None or frames.shape[0] < 1:
        raise ValueError("ReCaVSR input is empty")
    eng = _recavsr_engine()
    out = eng.upscale_images(
        frames, scale=float(scale), model_file=model_file or None,
        color_fix=color_fix, seed=int(seed), kernels=kernels, kv_offload=bool(kv_offload),
    )
    if out.is_cuda:
        out = out.cpu()
    return out.float().clamp(0, 1)


# ===========================================================================
# Steppe 生成式潜空间超分（内置运行时 steppe/，上游 TensorForger/ComfyUI-Steppe，MIT）
# ---------------------------------------------------------------------------
# 2x 空间细节生成 + 可选 2x 智能补帧，全部在 Wan 2.1 VAE 潜空间完成：解码即出图，
# 没有二次采样、不需要提示词。本插件里是“像素进、像素出”——内部自动做
#   IMAGE -> Wan 2.1 VAE 编码 -> Steppe 潜空间放大(1 步蒸馏) -> VAE 解码 -> IMAGE
# 权重与其它引擎共用目录（放进去重启即出现在下拉里）：
#   models/latent_upscale_models/steppe_wan_2_1_200M_1step.safetensors  默认，1 步，424 MB
#   models/latent_upscale_models/steppe_wan_2_1_20M_1step.safetensors   轻量，39MB，超大图/实时
#   models/latent_upscale_models/steppe_wan_2_1_200M_base.safetensors   基础模型（多步/CFG，研究用）
# FLUX.2 系列（steppe_flux_2_*）只放大图像，用内置的 Steppe 潜空间节点 / 译者节点。
# ===========================================================================
_STEPPE_CACHE = {}
_STEPPE_CHUNK_FRAMES = 81      # Wan VAE 4x 时域压缩：4k+1 帧一段，段间 1 帧重叠
_STEPPE_CHUNK_LATENTS = 21     # 解码分段：21 潜帧 = 81 像素帧，段间 1 潜帧重叠


def _steppe_nodes():
    """内置 Steppe 节点模块（同时提供运行时 API）。"""
    if "nodes" not in _STEPPE_CACHE:
        from . import steppe_nodes as _mod
        _STEPPE_CACHE["nodes"] = _mod
    return _STEPPE_CACHE["nodes"]


def _steppe_model_options():
    """主节点只列 Wan 2.1 档：像素域走 Wan VAE，FLUX.2 档留给 Steppe 潜空间节点。"""
    try:
        names = _steppe_nodes().list_models()
    except Exception:
        names = []
    wan = [n for n in names if "wan" in os.path.basename(n).lower()]
    wan.sort(key=lambda n: (0 if "200m_1step" in n.lower() else 1, n))
    return wan or ["steppe_wan_2_1_200M_1step.safetensors"]


def _steppe_pick_model(model_name):
    names = _steppe_nodes().list_models()
    wan = [n for n in names if "wan" in os.path.basename(n).lower()]
    if model_name and model_name in wan:
        return model_name
    for pref in ("steppe_wan_2_1_200M_1step", "steppe_wan_2_1"):
        for name in wan:
            if pref in name:
                return name
    if wan:
        return wan[0]
    if model_name and model_name in names:
        return model_name
    return names[0]


def _steppe_load_upscaler(path):
    """按文件缓存 Steppe 放大模型（bf16 优先，显存里只留一份）。"""
    key = (path, os.path.getmtime(path))
    cached = _STEPPE_CACHE.get("upscaler")
    if cached and cached[0] == key:
        return cached[1]
    try:
        dtype = torch.bfloat16 if model_management.should_use_bf16(
            model_management.get_torch_device()) else torch.float32
    except Exception:
        dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float32
    print(f"[BSAI-H3-upscale] Steppe: loading {os.path.basename(path)} ({str(dtype).split('.')[-1]})", flush=True)
    upscaler = _steppe_nodes().load_upscaler_file(path, dtype)
    _STEPPE_CACHE["upscaler"] = (key, upscaler)
    return upscaler


def _steppe_wan_vae():
    """Steppe 的 Wan 2.1 VAE（编码/解码），模型库里已有 fp32 版本。"""
    cached = _STEPPE_CACHE.get("vae")
    if cached is not None:
        return cached
    import comfy.sd
    import comfy.utils
    candidates = ("wan_2.1_vae_fp32.safetensors", "wan_2.1_vae.safetensors",
                  "wan_2.1_vae_bf16.safetensors", "Wan2.1_VAE.pth")
    path = next((p for p in (folder_paths.get_full_path("vae", n) for n in candidates)
                 if p and os.path.isfile(p)), None)
    if path is None:
        raise FileNotFoundError(
            "Steppe 需要 Wan 2.1 VAE 编解码：请把 wan_2.1_vae_fp32.safetensors 放到 models/vae/。")
    print(f"[BSAI-H3-upscale] Steppe: loading Wan 2.1 VAE {os.path.basename(path)}", flush=True)
    vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(path))
    vae.throw_exception_if_invalid()
    _STEPPE_CACHE["vae"] = vae
    return vae


@torch.no_grad()
def _steppe_encode(vae, frames):
    """IMAGE [B,H,W,C] -> Wan 2.1 原始潜变量 [1,16,T,h,w]（长片按 81 帧分段，段间重叠 1 帧）。"""
    total = frames.shape[0]
    if total <= _STEPPE_CHUNK_FRAMES:
        return vae.encode(frames)
    latents = None
    step = _STEPPE_CHUNK_FRAMES - 1
    start = 0
    while start < total:
        part = frames[start:start + _STEPPE_CHUNK_FRAMES]
        if part.shape[0] < 5:
            break
        lat = vae.encode(part)
        if latents is None:
            latents = lat
        else:
            latents = torch.cat([latents, lat[:, :, 1:]], dim=2)
        if start + _STEPPE_CHUNK_FRAMES >= total:
            break
        start += step
    return latents


@torch.no_grad()
def _steppe_decode(vae, latents):
    """Wan 2.1 原始潜变量 -> IMAGE [T,H,W,C]（长片按 21 潜帧分段，段间重叠 1 潜帧）。"""
    total = latents.shape[2]

    def decode_part(part):
        out = vae.decode(part)
        # comfy 的视频 VAE 解码给出 [B, T, H, W, C]（B 恒为 1），摊平成帧序列
        return out[0] if out.dim() == 5 else out

    if total <= _STEPPE_CHUNK_LATENTS:
        return decode_part(latents)
    pixels = None
    start = 0
    while start < total:
        lo = start - 1 if start > 0 else 0
        hi = min(total, lo + _STEPPE_CHUNK_LATENTS)
        out = decode_part(latents[:, :, lo:hi])
        if start > 0:
            out = out[1:]
        pixels = out if pixels is None else torch.cat([pixels, out], dim=0)
        if hi >= total:
            break
        start = hi
    return pixels


def _steppe_upscale(frames, scale=4.0, temporal=False, hff=0.9, guidance=1.0,
                    steps=0, seed=0, model_name=""):
    """Steppe 生成式超分（像素进、像素出）。

    frames    : IMAGE [B,H,W,3] float 0..1
    scale     : 目标倍率；Steppe 原生 2x，4x 走两次串联，非整数倍最后精确缩放
    temporal  : True = 同时 2x 智能补帧（Wan 2.1 模型支持，帧数 B -> 2B-1）
    hff       : 细节/锐度目标 0..1（-1 = 让模型自己决定）
    guidance  : 1 步模型蒸馏引导（1 = 关，2 也可）；基础模型为 CFG
    steps     : 基础模型采样步数，0 = 模型推荐（1 步模型忽略）
    seed      : 初始噪声种子
    returns   : IMAGE [B*2-1 或 B, H*scale, W*scale, 3] 0..1
    """
    if frames is None or frames.shape[0] < 1:
        raise ValueError("Steppe input is empty")
    nodes = _steppe_nodes()
    name = _steppe_pick_model(model_name)
    path = nodes.resolve_model_path(name)
    upscaler = _steppe_load_upscaler(path)
    vae = _steppe_wan_vae()
    device = model_management.get_torch_device()
    # 模型按需搬到显卡（加载时留在 CPU，424 MB，跑完不主动搬迁以免和 ComfyUI 抢显存）
    try:
        if next(upscaler.model.parameters()).device != device:
            upscaler.model.to(device)
    except StopIteration:
        pass

    frames = frames[..., :3].float().clamp(0, 1)
    in_frames, in_h, in_w = frames.shape[0], frames.shape[1], frames.shape[2]
    do_temporal = bool(temporal) and in_frames > 1 and bool(upscaler.supports_temporal)
    if temporal and not do_temporal and in_frames > 1:
        print("[BSAI-H3-upscale] Steppe: this model upscales spatially only, temporal ignored", flush=True)

    print(f"[BSAI-H3-upscale] Steppe: encode {in_frames} frames {in_w}x{in_h} -> Wan 2.1 latent", flush=True)
    latents = _steppe_encode(vae, frames)
    if latents is None:
        raise RuntimeError("Steppe: VAE encode failed (input too short)")
    latents = latents.to(device)

    # 2x per pass; 4x 及以上串联两次（上游推荐的 512->1024->2048 路线）
    try:
        passes = max(1, min(3, int(math.ceil(math.log2(max(2.0, float(scale)))))))
    except Exception:
        passes = 1
    for index in range(passes):
        use_temporal = do_temporal and index == 0
        settings = nodes.UpscaleSettings(
            spatial=True,
            temporal=use_temporal,
            hff=None if float(hff) < 0 else float(hff),
            guidance=float(guidance),
            steps=None if int(steps) <= 0 else int(steps),
            seed=int(seed),
        )
        print(f"[BSAI-H3-upscale] Steppe: pass {index + 1}/{passes} "
              f"(spatial x2{', temporal x2' if use_temporal else ''})", flush=True)
        latents = upscaler.upscale(latents, settings, device).float()
        latents = latents.to(model_management.intermediate_device())
        model_management.soft_empty_cache()

    print("[BSAI-H3-upscale] Steppe: decode latent -> pixels", flush=True)
    out = _steppe_decode(vae, latents.to(device))
    if out.is_cuda:
        out = out.cpu()
    del latents
    model_management.soft_empty_cache()

    target_frames = 2 * in_frames - 1 if do_temporal else in_frames
    if out.shape[0] > target_frames:
        out = out[:target_frames]
    target_h = int(round(in_h * float(scale)))
    target_w = int(round(in_w * float(scale)))
    target_h += target_h % 2
    target_w += target_w % 2
    if out.shape[1] != target_h or out.shape[2] != target_w:
        out = F.interpolate(out.permute(0, 3, 1, 2), size=(target_h, target_w),
                            mode="bilinear", align_corners=False)
        out = out.permute(0, 2, 3, 1).contiguous()
    return out.float().clamp(0, 1)


# KandinskySR 2.0（内置运行时：ImageSR 1 步 / VideoSR 2 步蒸馏）---------------------
# 运行时代码已内置到本插件的 kandinsky_sr_vendor/（上游 PedroMarinhoDev/ComfyUI-KandinskySR，
# MIT，含 LICENSE/NOTICE），**不再需要外部节点包 ComfyUI-KandinskySR**：
#   ImageSR 2.0：单张图，1 步采样，x2 / x4，FLUX.1 VAE（models/vae/ae.safetensors）
#   VideoSR 2.0：帧序列，2 步蒸馏 π-Flow，x2 / x2.25 / x4，KVAE + x2/x4 潜空间放大器
# 权重目录（folder_paths 递归扫描，节点下拉里的相对名就是 kandinsky-sr/xxx）：
#   models/diffusion_models/kandinsky-sr/
#     kandinsky_image_sr_2.0_int8_convrot.safetensors          (5.14 GB)
#     kandinsky6_vsr_2.0_distilled2steps_int8_convrot.safetensors (1.96 GB)
#   models/vae/kandinsky-sr/kandinsky_kvae_3d_2.0_t4s16_bf16.safetensors (3.48 GB)
#   models/latent_upscale_models/kandinsky-sr/kandinsky6_sr_latent_upscaler_x2_bf16.safetensors
#                                             ..._x4_bf16.safetensors
# 视频放大器的两个文件（x2 / x4）由加载器强制校验，即使只跑 2x 也必须齐。
_KAND_VENDOR_DIR = "kandinsky_sr_vendor"
_KAND_VENDOR_PKG = "_bsai_kandinsky_sr_vendor"
_KAND_SUB = "kandinsky-sr"
_KAND_IMAGE_FILE = _KAND_SUB + "/kandinsky_image_sr_2.0_int8_convrot.safetensors"
_KAND_VIDEO_FILE = _KAND_SUB + "/kandinsky6_vsr_2.0_distilled2steps_int8_convrot.safetensors"
_KAND_KVAE_FILE = _KAND_SUB + "/kandinsky_kvae_3d_2.0_t4s16_bf16.safetensors"
_KAND_LU2_FILE = _KAND_SUB + "/kandinsky6_sr_latent_upscaler_x2_bf16.safetensors"
_KAND_LU4_FILE = _KAND_SUB + "/kandinsky6_sr_latent_upscaler_x4_bf16.safetensors"
_KAND_V2_REGISTRY = {}
_KAND_V2_REPO = "https://huggingface.co/PedroMarinhoDev/Kandinsky-SR-ComfyUI"


def _kand_v2_pack():
    """导入插件内置的 kandinsky_sr 运行时（kandinsky_sr_vendor/）。

    只依赖包内模块（image / video / pipeline / video_io），不注册节点、不改上游源码。
    用独立包名加载，避免和别的 ComfyUI 节点包里的同名 kandinsky_sr 冲突。
    """
    cached = _KAND_V2_REGISTRY.get("pack")
    if cached:
        return cached
    vendor_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), _KAND_VENDOR_DIR)
    if not os.path.isdir(os.path.join(vendor_dir, "kandinsky_sr")):
        raise RuntimeError(
            "KandinskySR 2.0 的内置运行时缺失：本插件目录下应有 " + _KAND_VENDOR_DIR
            + "/kandinsky_sr/。请重新下载完整插件包（含该目录）后重启 ComfyUI。")
    root = _load_plugin_package(vendor_dir, _KAND_VENDOR_PKG)
    try:
        importlib.import_module(_KAND_VENDOR_PKG + ".kandinsky_sr")
        importlib.import_module(_KAND_VENDOR_PKG + ".kandinsky_sr.image.loader")
        importlib.import_module(_KAND_VENDOR_PKG + ".kandinsky_sr.image.upscale")
        importlib.import_module(_KAND_VENDOR_PKG + ".kandinsky_sr.kernels.fused")
        importlib.import_module(_KAND_VENDOR_PKG + ".kandinsky_sr.video.kvae")
        importlib.import_module(_KAND_VENDOR_PKG + ".kandinsky_sr.video.loader")
        importlib.import_module(_KAND_VENDOR_PKG + ".kandinsky_sr.video.nodes")
        importlib.import_module(_KAND_VENDOR_PKG + ".kandinsky_sr.video.pipeline")
        importlib.import_module(_KAND_VENDOR_PKG + ".kandinsky_sr.video.video_io")
        image_runtime = importlib.import_module(_KAND_VENDOR_PKG + ".kandinsky_sr.image")
        video_runtime = importlib.import_module(_KAND_VENDOR_PKG + ".kandinsky_sr.video")
    except Exception as error:  # noqa: BLE001
        raise RuntimeError(
            "KandinskySR 2.0 内置运行时导入失败（需要 ComfyUI 0.8.0+ / PyTorch 2.8+，"
            "且插件目录未损坏）：" + repr(error)) from error
    pack = {
        "root": root,
        "image": image_runtime,
        "video": video_runtime,
        "pipeline": video_runtime.pipeline,
        "video_io": video_runtime.video_io,
    }
    _KAND_V2_REGISTRY["pack"] = pack
    return pack


def _kand_v2_path(folder, rel):
    path = folder_paths.get_full_path(folder, rel)
    if not path or not os.path.isfile(path) or os.path.getsize(path) <= 0:
        bases = list(folder_paths.folder_names_and_paths.get(folder, ((), ()))[0]) if hasattr(
            folder_paths, "folder_names_and_paths") else []
        raise RuntimeError(
            "KandinskySR 2.0 权重缺失：models/" + folder + "/" + rel + "\n"
            "  ComfyUI 扫描到该模型目录 " + str(bases) + "，但里面没有这个文件。\n"
            "  常见原因：models 下的子目录软链接（junction）失效 / 只存在于另一份 ComfyUI 安装。\n"
            "  从 " + _KAND_V2_REPO + " 下载同名文件（保持 kandinsky-sr/ 子目录）放到上述任一路径后重试。")
    return path


def _kand_v2_bundle(folder, rel, loader):
    path = _kand_v2_path(folder, rel)
    key = (path, os.path.getmtime(path), os.path.getsize(path))
    cache = _KAND_V2_REGISTRY.setdefault(folder + ":" + rel, {})
    if cache.get("key") == key:
        return cache["value"]
    print(f"[BSAI-H3-upscale] KandinskySR: loading {folder}/{rel}", flush=True)
    value = loader(path)
    cache.clear()
    cache.update(key=key, value=value)
    return value


def _kand_v2_image_model():
    pack = _kand_v2_pack()
    return _kand_v2_bundle("diffusion_models", _KAND_IMAGE_FILE,
                           lambda p: pack["image"].loader.load(p))


def _kand_v2_flux_vae():
    """ImageSR 用的是原版 FLUX.1 VAE（models/vae/ae.safetensors），走 ComfyUI 自带 VAELoader。"""
    cached = _KAND_V2_REGISTRY.get("ae_vae")
    if cached:
        return cached
    import comfy.sd
    import comfy.utils
    path = _kand_v2_path("vae", "ae.safetensors")
    print("[BSAI-H3-upscale] KandinskySR: loading VAE ae.safetensors", flush=True)
    sd = comfy.utils.load_torch_file(path)
    vae = comfy.sd.VAE(sd=sd)
    vae.throw_exception_if_invalid()
    _KAND_V2_REGISTRY["ae_vae"] = vae
    return vae


def _kand_v2_video_models():
    """VSR DiT + KVAE 各一份（主卡），x2 / x4 放大器按需读取（与官方加载器同等结构）。"""
    pack = _kand_v2_pack()
    video = pack["video"]
    paths = {
        "dit": _kand_v2_path("diffusion_models", _KAND_VIDEO_FILE),
        "kvae": _kand_v2_path("vae", _KAND_KVAE_FILE),
        "x2": _kand_v2_path("latent_upscale_models", _KAND_LU2_FILE),
        "x4": _kand_v2_path("latent_upscale_models", _KAND_LU4_FILE),
    }
    key = tuple(sorted(paths.items())) + tuple(os.path.getsize(p) for p in paths.values())
    cache = _KAND_V2_REGISTRY.get("video_models")
    if cache and cache["key"] == key:
        return cache["value"]
    print("[BSAI-H3-upscale] KandinskySR: loading VSR DiT + KVAE "
          f"{_KAND_VIDEO_FILE} / {_KAND_KVAE_FILE}", flush=True)
    card = pack["pipeline"].Card(video.loader.load_dit(paths["dit"]),
                                 video.kvae.load_kvae(paths["kvae"]))
    models = video.nodes.VideoSRModels([card], {2: paths["x2"], 4: paths["x4"]})
    _KAND_V2_REGISTRY["video_models"] = {"key": key, "value": models}
    return models


class _KandFrameSink:
    """把 VideoSR 的输出帧收进内存：官方用 mp4 Writer 落盘，这里换成帧缓冲。

    参数顺序与 video_io.Writer 一致，plugins 里只在 run() 内部被调用。
    """

    def __init__(self, path, width, height, fps, encoder, device, audio=None, **kwargs):
        self.width, self.height, self.frames = int(width), int(height), []

    def put(self, frames):
        self.frames.append(frames.detach().to("cpu", copy=True))

    def close(self):
        pass

    def abort(self):
        pass


def _kand_v2_image(frames, factor, creativity=4, tile_batch=1, kernels="fast"):
    pack = _kand_v2_pack()
    model, vae = _kand_v2_image_model(), _kand_v2_flux_vae()
    out = pack["image"].upscale.upscale(model, vae, frames.float().clamp(0, 1),
                                        int(factor), int(creativity), int(tile_batch), kernels)
    return out.float().clamp(0, 1)


def _kand_v2_video(frames, scale, seed=42, overlap=0.2, kernels="fast",
                   stitch="pixels", window_frames=361):
    pack = _kand_v2_pack()
    video = pack["video"]
    models = _kand_v2_video_models()
    # 本插件节点输出的是帧序列，不做 24fps 抽帧（否则输出帧数会和输入不一致）。
    source = pack["video_io"].ArrayFrames(frames.float().clamp(0, 1), 24.0)
    sink = _KandFrameSink("", 0, 0, 24.0, "auto", models.cards[0].device)
    # 包的 run() 用 SCALES 字典取倍率，必须先转成 "2x"/"2.25x"/"4x" 键
    if float(scale) >= 3.0:
        scale_key = "4x"
    elif float(scale) >= 2.1:
        scale_key = "2.25x"
    else:
        scale_key = "2x"
    original = video.nodes.Writer
    video.nodes.Writer = lambda *a, **k: sink
    try:
        video.nodes.KandinskyVideoSRUpscale.run(
            models, source, scale_key, int(seed), float(overlap), "auto",
            kernels, stitch, int(window_frames), models.cards[0].device, time.perf_counter())
    finally:
        video.nodes.Writer = original
    if not sink.frames:
        raise RuntimeError("KandinskySR 2.0 视频放大没有产出帧（window/scale 参数异常？）")
    out = torch.cat(sink.frames, dim=0).float().div_(255)
    return out.clamp(0, 1)


def _kandinsky_native(scale, native="Auto"):
    """目标倍率 → 原生倍率标签。Auto 按常用阈值就近取 2 / 2.25 / 4。

    兼容旧版工作流：kand_native 那时是整数（2 / 4）。
    """
    labels = {"x2": 2.0, "x2.25": 2.25, "x4": 4.0}
    if isinstance(native, (int, float)) and not isinstance(native, bool):
        native = {2: "x2", 2.25: "x2.25", 4: "x4"}.get(float(native), "Auto")
    elif isinstance(native, str) and native.strip() in ("2", "2.0", "4", "4.0", "2.25"):
        native = {"2": "x2", "2.0": "x2", "2.25": "x2.25", "4": "x4", "4.0": "x4"}[native.strip()]
    if native in labels:
        return native, labels[native]
    value = float(scale)
    if value <= 2.05:
        return "x2", 2.0
    if value <= 2.7:
        return "x2.25", 2.25
    return "x4", 4.0


def _kandinsky_upscale(frames, scale, native="Auto", mode="Auto", steps=2, tiles_batch=1,
                       overlap=0.2, use_lu=True, fps=24.0, seed=42, creativity=4,
                       kernels="fast", stitch="pixels", window_frames=361):
    """KandinskySR 2.0：按输入自动分流（1 帧 = 图像 1 步 / 多帧 = 视频 2 步）。

    frames      : IMAGE [B,H,W,3] float32 0..1（B=1 视为单图）
    mode        : Auto / 图像 / 视频 —— 手动覆盖自动判定
    scale       : 目标倍率（任意 1.0~8.0；原生 2 / 2.25 / 4，图像仅 2 / 4）
    native      : Auto / x2 / x2.25 / x4 —— 锁定原生倍率
    creativity  : 图像路线细节创造强度 0-8（4 = 官方默认）
    steps       : 视频路线 π-Flow 步数（distilled2steps 权重固定 2）
    kernels     : fast（Triton 融合核，推荐）/ exact（参考实现逐位对齐）
    stitch      : 视频路线 pixels（逐块解码融合）/ latent（先融潜变量再解码，更快）
    window_frames: 视频单窗帧数（1+8k，默认 361 ≈ 15s@24fps）
    use_lu      : 兼容旧参数；新管线视频路线固定带潜空间放大器（x2/x4 两个文件必需）
    """
    if frames is None or frames.shape[0] < 1:
        raise ValueError("KandinskySR input is empty")
    total, in_h, in_w = int(frames.shape[0]), int(frames.shape[1]), int(frames.shape[2])
    requested = float(scale)

    # 归一旧版工作流的下挂值（VALIDATE_INPUTS 放行后由这里收口）：
    # kand_tiles_batch=0 → 1；kand_overlap 可能存 1.0 → 0.9；kand_window 保证是 1+8k。
    tiles_batch = max(1, min(16, int(tiles_batch or 1)))
    overlap = max(0.0, min(0.9, float(overlap)))
    window_frames = max(17, min(505, int(window_frames or 361)))
    window_frames = ((window_frames - 1) // 8) * 8 + 1
    creativity = max(0, min(8, int(creativity)))
    steps = max(1, int(steps or 2))

    forced = {"图像": "image", "image": "image", "视频": "video", "video": "video"}.get(mode, None)
    route = forced or ("image" if total == 1 else "video")
    label, native_scale = _kandinsky_native(requested, native)
    t0 = time.time()

    if route == "image":
        factor = 2 if float(native_scale) <= 2.25 else 4
        print(f"[BSAI-H3-upscale] KandinskySR ImageSR x{factor}: {in_w}x{in_h}, "
              f"creativity={creativity}, kernels={kernels}", flush=True)
        out = _kand_v2_image(frames, factor, creativity=creativity,
                             tile_batch=tiles_batch, kernels=kernels)
        done_scale = factor
    else:
        vscale = 2.0 if requested <= 2.05 else (2.25 if requested <= 2.7 else 4.0)
        if native != "Auto":
            vscale = {"x2": 2.0, "x2.25": 2.25, "x4": 4.0}.get(native, vscale)
        print(f"[BSAI-H3-upscale] KandinskySR VideoSR x{vscale:g}: {total}f {in_w}x{in_h}, "
              f"steps=2, kernels={kernels}, stitch={stitch}, window={window_frames}", flush=True)
        out = _kand_v2_video(frames, vscale, seed=seed, overlap=overlap, kernels=kernels,
                             stitch=stitch, window_frames=window_frames)
        done_scale = vscale

    out = out.float().clamp(0, 1)
    print(f"[BSAI-H3-upscale] KandinskySR done in {time.time() - t0:.1f}s -> "
          f"{int(out.shape[2])}x{int(out.shape[1])} ({int(out.shape[0])}f, {route})", flush=True)

    th = int(round(in_h * requested)); tw = int(round(in_w * requested))
    th += th % 2; tw += tw % 2
    if (int(out.shape[1]), int(out.shape[2])) != (th, tw):
        out = F.interpolate(out.permute(0, 3, 1, 2), size=(th, tw), mode="bicubic",
                            align_corners=False).permute(0, 2, 3, 1).contiguous()
        print(f"[BSAI-H3-upscale] KandinskySR resized x{done_scale:g} -> x{requested:.2f} "
              f"({tw}x{th})", flush=True)
    return out


def _rtx_upscale(frames, scale, quality="Ultra"):
    """NVIDIA RTX Video Super Resolution (nvidia-vfx, no model files).
    直接内联 nvvfx 调用，不再依赖 ComfyUI-Yuan-Tool 插件。"""
    try:
        import nvvfx
    except ImportError as e:
        raise ImportError(
            "nvidia-vfx package not installed. Run: pip install nvidia-vfx"
        ) from e

    MAX_PIXELS = 1024 * 1024 * 16
    quality_mapping = {
        "Low": nvvfx.effects.QualityLevel.LOW,
        "Medium": nvvfx.effects.QualityLevel.MEDIUM,
        "High": nvvfx.effects.QualityLevel.HIGH,
        "Ultra": nvvfx.effects.QualityLevel.ULTRA,
    }
    selected_quality = quality_mapping.get(quality, nvvfx.effects.QualityLevel.HIGH)

    _, h, w, c = frames.shape
    output_width = max(8, round(w * scale / 8) * 8)
    output_height = max(8, round(h * scale / 8) * 8)
    out_pixels = output_width * output_height
    batch_size = max(1, MAX_PIXELS // out_pixels)

    print(f"[BSAI-H3-upscale-4K] RTX VSR: {w}x{h} -> {output_width}x{output_height}, quality={quality}, batch={batch_size}", flush=True)

    out_tensor = torch.empty(
        (frames.shape[0], output_height, output_width, c),
        device=frames.device,
        dtype=frames.dtype,
    )
    with nvvfx.VideoSuperRes(selected_quality) as sr:
        sr.output_width = output_width
        sr.output_height = output_height
        sr.load()
        for i in range(0, frames.shape[0], batch_size):
            batch = frames[i:i + batch_size]
            batch_cuda = batch.cuda().permute(0, 3, 1, 2).float().contiguous()
            for j in range(batch_cuda.shape[0]):
                input_frame = batch_cuda[j]  # (3, H, W) CUDA float32
                dlpack_out = sr.run(input_frame).image
                # 官方要求 from_dlpack 后立即 .clone()，否则 capsule 二次释放导致原生崩溃
                up = torch.from_dlpack(dlpack_out).clone()  # (3, out_H, out_W)
                out_tensor[i + j: i + j + 1] = up.movedim(0, -1).unsqueeze(0).cpu()

    out_tensor = out_tensor.cpu()
    return out_tensor.float().clamp(0, 1)


def _rtx_vfx_upscale(frames, scale, op="Denoise", level="ULTRA", strength=1.0):
    """NVIDIA RTX VFX 去噪/去模糊（官方 ComfyUI_Nvidia_VFX_Nodes 同款 nvvfx
    DENOISE_*/DEBLUR_* 档位，同分辨率处理，无模型文件，全部在 RTX 显卡上完成）。

    阶段1：按 op 执行同分辨率去噪/去模糊（官方语义：DENOISE/DEBLUR 保持输入尺寸）；
    阶段2：若 scale > 1.0 再用 RTX ULTRA 放大到目标倍率（先清理后放大）。
    要求：NVIDIA RTX 显卡 + nvidia-vfx 库（pip install nvidia-vfx）。
    """
    try:
        import nvvfx
    except ImportError as e:
        raise ImportError(
            "nvidia-vfx package not installed. Run: pip install nvidia-vfx"
        ) from e

    op_prefix = "DENOISE" if str(op).lower().startswith("denoise") else "DEBLUR"
    level_name = str(level).strip().upper()
    if level_name not in ("LOW", "MEDIUM", "HIGH", "ULTRA"):
        level_name = "ULTRA"
    quality = getattr(nvvfx.QualityLevel, f"{op_prefix}_{level_name}")

    # 阶段1：同分辨率去噪/去模糊（DENOISE/DEBLUR 保持输入尺寸）
    _, h, w, c = frames.shape
    frames_cuda = frames.cuda().permute(0, 3, 1, 2).float().contiguous()
    cleaned = torch.empty((frames.shape[0], h, w, c), device="cpu", dtype=torch.float32)
    print(f"[BSAI-H3-upscale-4K] RTX VFX {op_prefix}_{level_name}: {w}x{h} -> same-resolution cleanup (strength={strength})", flush=True)
    with nvvfx.VideoSuperRes(quality=quality, strength=float(strength)) as fx:
        fx.output_width = w
        fx.output_height = h
        fx.load()
        for i, frame in enumerate(frames_cuda):
            dlpack_out = fx.run(frame).image
            # 官方要求 from_dlpack 后立即 .clone()，否则 capsule 二次释放导致原生崩溃
            up = torch.from_dlpack(dlpack_out).clone()  # (3, H, W)
            cleaned[i] = up.movedim(0, -1)
    cleaned = cleaned.float().clamp(0, 1)

    # 阶段2：需要放大时用 RTX ULTRA 放大（先清理后放大）
    if scale is not None and float(scale) > 1.0:
        return _rtx_upscale(cleaned, float(scale), quality="Ultra")
    return cleaned


# ---------------------------------------------------------------------------
# DLSS 5 engine wrapper (NVIDIA DLSS Super Resolution + Neural Rendering)
# ---------------------------------------------------------------------------
# 底座 = video2dlssnr.exe —— 纯 C++17/D3D12 的 DLSS 视频超分 CLI（工具本体 MIT），
# 通过 NVIDIA NGX 调用：
#   * DLSS Super Resolution (nvngx_dlss.dll)  —— 真正把画面放大的超分引擎
#   * DLSS Neural Rendering (nvngx_dlssnr.dll) —— NGX feature 18，超分后再加细节
# 两个 DLL 均为 NVIDIA 专有、不可再分发：由用户自行获取（NVIDIA 驱动包 / DLSS SDK
# / 社区整合包），放到 exe 同目录即可；本插件只做“本机调用”，与 Topaz 引擎同一
# 设计哲学（v1.8.2）。这也是 OptiScaler DLSS5 背后的同一套引擎——OptiScaler 以
# 游戏内注入（dxgi.dll + ReShade + RenoDX）方式驱动它，ComfyUI 视频处理无法复用
# 其注入方式，故改为经 video2dlssnr 以“原始 RGBA 管道”驱动，帧不落盘、不转码。
#
# 要求: NVIDIA RTX 显卡；Neural Rendering 需要驱动 >= 616.56（低于此版本时
#       driver NGX 会以 OutOfDate 拒绝 feature 18，纯 DLSS 超分仍可用）。
import re as _re
import subprocess as _sp

_DLSSNR_STYLES = {"Default": 0, "Natural": 1, "Cinematic": 2}
_DLSSNR_PRESETS = {"Default": 0, "Preset 1": 1, "Preset 2": 2, "Preset 3": 3}
_DLSSNR_ENGINES = ["auto", "nvof", "lk"]
_DLSSNR_DLL_NAMES = ("nvngx_dlss.dll", "nvngx_dlssnr.dll", "nvngx.dll_dlssnr.dll")


def _dlssnr_exe_dir():
    """Standard ComfyUI models/DLSS5 directory (create if needed)."""
    d = os.path.join(folder_paths.models_dir, "DLSS5")
    try:
        os.makedirs(d, exist_ok=True)
    except Exception:
        pass
    return d


def _dlssnr_sibling_candidates():
    """Sibling integration packs on the same level as this pack that already
    ship a video2dlssnr runtime (already-extracted exe or the release zip).

    层级：插件 -> custom_nodes -> ComfyUI -> 整合包根；在「整合包根的上一层」
    （及历史 C:\\BSAI 树）枚举名称含 comfy/bsai/aki 的同级目录，精确拼三种已知
    布局探测其 DLSS5 目录。本包自身被排除，绝不做全盘遍历。

    Walk up from the plugin to the pack root, then probe same-level siblings
    (plus the legacy C:\\BSAI tree) at the three known DLSS5 layouts -- exact
    path checks only, this pack itself excluded, no full-disk walk.
    """
    here = os.path.dirname(os.path.abspath(__file__))
    cf_root = os.path.dirname(os.path.dirname(here))        # .../<pack>/ComfyUI
    pack = os.path.dirname(cf_root)                          # .../<pack>
    # Only the install's own neighbourhood is searched: a fixed absolute path
    # (or any folder beside the ComfyUI install) would let an unrelated local
    # tree supply the executable that is about to be run.
    bases = [os.path.dirname(pack)]
    rel_layouts = (
        (os.path.join("ComfyUI", "models", "DLSS5"),),
        (os.path.join("models", "DLSS5"),),
        ("DLSS5",),
    )
    out, seen = [], set()
    my_name = os.path.basename(pack).lower()
    for parent in bases:
        if not parent or not os.path.isdir(parent):
            continue
        try:
            names = sorted(os.listdir(parent))
        except OSError:
            continue
        for nm in names:
            if not nm or nm.lower() == my_name:
                continue
            low = nm.lower()
            if not (("comfy" in low) or ("bsai" in low) or ("aki" in low)):
                continue
            base = os.path.join(parent, nm)
            if not os.path.isdir(base):
                continue
            for (rel,) in rel_layouts:
                d = os.path.join(base, rel)
                if not os.path.isdir(d):
                    continue
                try:
                    entries = os.listdir(d)
                except OSError:
                    continue
                for fn in entries:
                    lowf = fn.lower()
                    hit = None
                    if lowf == "video2dlssnr.exe":
                        hit = os.path.join(d, fn)
                    elif lowf.endswith(".zip") and "video2dlssnr" in lowf:
                        hit = os.path.join(d, fn)
                    if hit:
                        p = os.path.normpath(hit)
                        if p not in seen:
                            seen.add(p); out.append(p)
    return out


def _dlssnr_pack_candidates():
    """Locate video2dlssnr packs under the install-derived area + known roots.

    顺序：安装路径兄弟整合包（精确命中，最省事）→ VIDEO2DLSSNR_PACK_DIR →
    历史默认 C:\\BSAI\\DLSS5（有界深度遍历）。返回“已解出的 exe”与“整合包 zip”
    两类路径，调用方可直接使用 exe 或自动从 zip 解包部署。

    Order: sibling packs derived from the live install path (exact hits first)
    → VIDEO2DLSSNR_PACK_DIR → the legacy C:\\BSAI\\DLSS5 root (bounded walk).
    Returns both already-extracted exe paths and integration zip paths, so the
    caller can either use the exe directly or auto-provision from a zip.
    """
    out = _dlssnr_sibling_candidates()
    seen = set(out)
    roots = []
    env = os.environ.get("VIDEO2DLSSNR_PACK_DIR", "").strip().strip('"')
    if env:
        roots.append(env)
    for root in roots:
        if not os.path.isdir(root):
            continue
        try:
            for dirpath, _dirs, files in os.walk(root):
                depth = dirpath[len(root):].count(os.sep)
                if depth > 4:
                    continue
                for fn in files:
                    low = fn.lower()
                    if low == "video2dlssnr.exe":
                        p = os.path.normpath(os.path.join(dirpath, fn))
                        if p not in seen:
                            seen.add(p); out.append(p)
                    elif low.endswith(".zip") and "video2dlssnr" in low:
                        p = os.path.normpath(os.path.join(dirpath, fn))
                        if p not in seen:
                            seen.add(p); out.append(p)
        except OSError:
            continue
    return out


def _dlssnr_provision():
    """Auto-provision video2dlssnr.exe + runtime DLLs from a local pack zip
    into <ComfyUI>/models/DLSS5/. Returns exe path or None.

    Pack search order: VIDEO2DLSSNR_ZIP env var, then install-derived sibling
    packs (other ComfyUI roots next to this one, e.g. G:\\...\\Comfyui_BSAI),
    then the legacy C:\\BSAI\\DLSS5 tree. Only the runnable artifacts (.exe +
    nvngx_* dlls) are copied; proprietary DLLs stay user-supplied — this just
    unpacks what the user already owns, same design philosophy as the Topaz
    engine (v1.8.2).
    """
    dest = _dlssnr_exe_dir()
    exe = os.path.join(dest, "video2dlssnr.exe")
    if os.path.isfile(exe):
        return exe
    zsrc = None
    env_zip = os.environ.get("VIDEO2DLSSNR_ZIP", "").strip().strip('"')
    if env_zip and os.path.isfile(env_zip):
        zsrc = env_zip
    else:
        zsrc = next((c for c in _dlssnr_pack_candidates()
                     if c.lower().endswith(".zip")), None)
    if not zsrc:
        return None
    try:
        import zipfile
        print(f"[BSAI-H3/DLSS5] local pack detected, auto-provisioning video2dlssnr -> {dest} ...", flush=True)
        with zipfile.ZipFile(zsrc) as zf:
            for m in zf.infolist():
                if m.is_dir():
                    continue
                rel = m.filename.replace("\\", "/")
                if not rel.startswith("video2dlssnr/out/"):
                    continue
                name = rel[len("video2dlssnr/out/"):]
                if not name or "/" in name:
                    continue
                if not (name.endswith(".exe") or name in _DLSSNR_DLL_NAMES):
                    continue
                target = os.path.join(dest, name)
                with zf.open(m) as s, open(target, "wb") as o:
                    o.write(s.read())
        if os.path.isfile(exe):
            print(f"[BSAI-H3/DLSS5] provisioned: {exe}", flush=True)
            return exe
    except Exception as e:
        print(f"[BSAI-H3/DLSS5] auto-provision failed: {e} (you can copy the whole video2dlssnr/out/ dir into {dest} manually)", flush=True)
    return None


def _dlssnr_find_exe():
    """Locate video2dlssnr.exe. Order: VIDEO2DLSSNR_EXE -> models/DLSS5 ->
    plugin bin/ -> known local packs (extracted exe, then zip auto-provision).
    Raises a clear error if missing."""
    cands = []
    env = os.environ.get("VIDEO2DLSSNR_EXE", "").strip().strip('"')
    if env:
        cands.append(env)
    cands.append(os.path.join(_dlssnr_exe_dir(), "video2dlssnr.exe"))
    cands.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "bin", "video2dlssnr.exe"))
    for c in cands:
        if c and os.path.isfile(c):
            return c
    # known local packs: prefer an already-extracted exe before unzipping
    for cand in _dlssnr_pack_candidates():
        if cand.lower().endswith(".exe"):
            print(f"[BSAI-H3/DLSS5] using local engine: {cand}", flush=True)
            return cand
    prov = _dlssnr_provision()
    if prov:
        return prov
    raise RuntimeError(
        "[BSAI-H3/DLSS5] video2dlssnr.exe not found. The DLSS 5 engine needs 4 files in " + _dlssnr_exe_dir() + " :\n"
        "  video2dlssnr.exe (0.4MB) + nvngx_dlss.dll (56MB) + nvngx_dlssnr.dll (158MB) + nvngx.dll_dlssnr.dll (13KB)\n"
        "Choose any one:\n"
        "  1) Set env var VIDEO2DLSSNR_EXE to the full exe path;\n"
        "  2) Copy the whole video2dlssnr/out/ dir (exe + 3 nvngx DLLs) into " + _dlssnr_exe_dir() + " ;\n"
        "  3) Put the exe into this plugin's bin/ dir;\n"
        "  4) If another ComfyUI pack on this machine already has these files under models/DLSS5/, the plugin auto-discovers it (or set env var VIDEO2DLSSNR_PACK_DIR to that dir);\n"
        "  5) Manually download video2dlssnr.exe from the official release page below and verify its SHA-256 before use.\n"
        "Project: https://github.com/DaniilSokolyuk/video2dlssnr"
    )


def _dlssnr_out_dims(in_w, in_h, width, scale):
    """Output size (even dims): width pins the aspect, else scale."""
    if width and width > 0:
        out_w, out_h = int(width), round(in_h * width / in_w)
    else:
        out_w, out_h = round(in_w * scale), round(in_h * scale)
    return out_w - out_w % 2, out_h - out_h % 2


_DLSSNR_MAX_DIM = 7680  # DLSS NR CreateFeature 输出上限（实测：8192 失败、7680 通过）


def _dlssnr_tiled_upscale(frames, scale, style, preset, intensity,
                          local_structure, local_tone, skin, global_tone,
                          detail, color, auto_mask, hdr, motion,
                          motion_engine, width, adapter):
    """目标超 DLSS NR 8K 上限时自动分块 + 重叠线性融合，任意尺寸可用。

    每块输出控制在 _DLSSNR_MAX_DIM 内（递归一次即收敛），块间 64px 重叠，
    用边缘线性 ramp 权重融合消除接缝。DLSS NR 是局部增强（local structure/
    tone/skin/detail），分块拼接质量损失极小。"""
    b, h, w, _ = frames.shape
    out_w, out_h = _dlssnr_out_dims(w, h, width, scale)
    cols = max(1, math.ceil(out_w / _DLSSNR_MAX_DIM))
    rows = max(1, math.ceil(out_h / _DLSSNR_MAX_DIM))
    ow = math.ceil(out_w / cols / 2) * 2          # 输出块宽（偶数，<= MAX_DIM）
    oh = math.ceil(out_h / rows / 2) * 2          # 输出块高
    ov_out = 64                                   # 输出域重叠
    iw = max(1, int(round(ow / scale)))           # 输入块基准宽
    ih = max(1, int(round(oh / scale)))
    out = torch.zeros(b, out_h, out_w, 3, dtype=torch.float32)
    wsum = torch.zeros(b, out_h, out_w, 1, dtype=torch.float32)
    for c in range(cols):
        ox = round(c * (out_w - ow) / max(cols - 1, 1)) if cols > 1 else 0
        for r in range(rows):
            oy = round(r * (out_h - oh) / max(rows - 1, 1)) if rows > 1 else 0
            x0 = min(max(0, int(round(ox / scale))), w - iw)
            y0 = min(max(0, int(round(oy / scale))), h - ih)
            blk = frames[:, y0:y0 + ih, x0:x0 + iw, :]
            try:
                sr = _dlssnr_upscale(
                    blk, scale=1.0, style=style, preset=preset,
                    intensity=intensity, local_structure=local_structure,
                    local_tone=local_tone, skin=skin, global_tone=global_tone,
                    detail=detail, color=color, auto_mask=auto_mask, hdr=hdr,
                    motion=motion, motion_engine=motion_engine,
                    width=ow, adapter=adapter)
            except RuntimeError as e:
                raise RuntimeError(
                    "[BSAI-H3/DLSS5] tiled SR failed (tile %d/%d, %dx%d): %s"
                    % (r * cols + c + 1, rows * cols, ow, oh, str(e)[:300]))
            # 输出块尺寸校正（scale 非整除时可能有 ±2px 偏差）
            if sr.shape[1] != oh or sr.shape[2] != ow:
                sr = torch.from_numpy(cv2.resize(
                    sr.numpy(), (ow, oh), interpolation=cv2.INTER_LANCZOS4))
            # 边缘线性 ramp 权重：中心 1，距块边 ov_out/2 内线性降到 0
            wgt = torch.ones(oh, ow, dtype=torch.float32)
            if oh > 2 * ov_out:
                ramp = torch.arange(oh, dtype=torch.float32)
                wgt = wgt * (torch.minimum(ramp, (oh - 1 - ramp))
                             .clamp(0, ov_out) / ov_out).view(oh, 1)
            if ow > 2 * ov_out:
                ramp = torch.arange(ow, dtype=torch.float32)
                wgt = wgt * (torch.minimum(ramp, (ow - 1 - ramp))
                             .clamp(0, ov_out) / ov_out).view(1, ow)
            out[:, oy:oy + oh, ox:ox + ow, :] += sr * wgt.unsqueeze(0).unsqueeze(-1)
            wsum[:, oy:oy + oh, ox:ox + ow, 0] += wgt
    return (out / wsum.clamp(min=1e-6)).clamp(0, 1)


def _dlssnr_upscale(frames, scale, style="Cinematic", preset="Default", intensity=1.0,
                    local_structure=1.0, local_tone=1.0, skin=0.0, global_tone=-1.0,
                    detail=1.0, color=0.0, auto_mask=False, hdr=False,
                    motion=True, motion_engine="auto", width=0, adapter=0):
    # 默认参数对齐视频实测（NickAI《VOSR 遇上 DLSS5》）：skin=0 保留原图肌肤肌理感，
    # color=0 避免神经渲染把皮肤处理得油腻（实测 color=1 皮肤发油没法看）；
    # detail 保持 1.0（视频建议 1 或更高）。
    """frames [B,H,W,3] float 0..1 CPU -> DLSS SR + Neural Rendering [B,H',W',3] float 0..1 CPU.

    Frames stream to video2dlssnr.exe as raw RGBA over a pipe and come back the
    same way — no ffmpeg, no temp files (mirrors the upstream ComfyUI nodes).
    """
    exe = _dlssnr_find_exe()
    src = frames.detach().cpu().clamp(0, 1).mul(255).round().to(torch.uint8).numpy()
    src = np.ascontiguousarray(src[..., :3])
    b, h, w, _ = src.shape
    if motion_engine not in _DLSSNR_ENGINES:
        motion_engine = "auto"
    out_w, out_h = _dlssnr_out_dims(w, h, width, scale)
    # 目标超 DLSS NR 上限（8K 宽边实测 7680 通过、8192 失败）时自动分块
    if max(out_w, out_h) > _DLSSNR_MAX_DIM:
        return _dlssnr_tiled_upscale(
            frames, scale, style=style, preset=preset, intensity=intensity,
            local_structure=local_structure, local_tone=local_tone, skin=skin,
            global_tone=global_tone, detail=detail, color=color,
            auto_mask=auto_mask, hdr=hdr, motion=motion,
            motion_engine=motion_engine, width=width, adapter=adapter)
    cmd = [exe, "--nr-video", "--nr-in", f"{w}x{h}", "--adapter", str(int(adapter)),
           "--nr-style", str(_DLSSNR_STYLES.get(style, 2)),
           "--nr-preset", str(_DLSSNR_PRESETS.get(preset, 0)),
           "--nr-intensity", f"{float(intensity)}",
           "--nr-local-structure", f"{float(local_structure)}",
           "--nr-local-tone", f"{float(local_tone)}",
           "--nr-skin", f"{float(skin)}",
           "--nr-global-tone", f"{float(global_tone)}",
           "--nr-detail", f"{float(detail)}",
           "--nr-color", f"{float(color)}",
           "--nr-ui-correction", "0",
           "--nr-motion", "1" if motion else "0",
           "--nr-motion-engine", motion_engine]
    if auto_mask:
        cmd.append("--nr-auto-mask")
    if hdr:
        cmd.append("--nr-hdr")
    if (out_w, out_h) != (w, h):
        cmd += ["--nr-width", str(out_w), "--nr-height", str(out_h)]

    alpha = np.full((b, h, w, 1), 255, np.uint8)
    rgba = np.concatenate([src, alpha], axis=3)
    print(f"[BSAI-H3/DLSS5] {os.path.basename(exe)} | {w}x{h} x{b} frames -> {out_w}x{out_h} "
          f"(style={style}, detail={detail}, motion={motion_engine})", flush=True)
    p = _sp.Popen(cmd, stdin=_sp.PIPE, stdout=_sp.PIPE, stderr=_sp.PIPE)
    err = []

    def feed():
        try:
            for i in range(b):
                p.stdin.write(rgba[i].tobytes())
            p.stdin.close()
        except (BrokenPipeError, OSError):
            pass

    def drain():
        prog = _re.compile(rb"^NRPROG (\d+) ")
        for raw in iter(p.stderr.readline, b""):
            if not prog.match(raw):
                line = raw.decode("utf-8", "replace").rstrip()
                if line:
                    err.append(line)

    tf = threading.Thread(target=feed, daemon=True)
    td = threading.Thread(target=drain, daemon=True)
    tf.start(); td.start()
    need = b * out_w * out_h * 4
    buf = bytearray(need)
    view = memoryview(buf)
    got = 0
    while got < need:
        n = p.stdout.readinto(view[got:])
        if not n:
            break
        got += n
    rc = p.wait()
    tf.join(timeout=5); td.join(timeout=5)
    if rc != 0 or got != need:
        raise RuntimeError(
            "[BSAI-H3/DLSS5] DLSS 5 SR failed (exit %s, got %d/%d bytes)\n%s\n"
            "Hint: an NVIDIA RTX GPU is required; Neural Rendering needs driver >= 616.56 "
            "(older drivers are rejected by NGX as OutOfDate for feature 18). Make sure nvngx_dlss.dll / "
            "nvngx_dlssnr.dll sit next to the exe." % (rc, got, need, "\n".join(err)[-2000:]))
    return (torch.from_numpy(
        np.frombuffer(buf, np.uint8).reshape(b, out_h, out_w, 4)[..., :3]).float() / 255.0)


# ---------------------------------------------------------------------------
# VOSR 2.0 (CVPR 2026) — Vision-Only Generative Image Super-Resolution
# 通过子进程调用外部VOSR推理脚本，逐帧处理视频。
# 仓库: https://github.com/cswry/VOSR
# ---------------------------------------------------------------------------

def _vosr_home():
    env = os.environ.get("VOSR_HOME", "").strip().strip('"')
    if env and os.path.isdir(env):
        return env
    base = getattr(folder_paths, "models_dir", "models")
    cands = []
    if base:
        cands.append(os.path.join(base, "VOSR"))  # ComfyUI/models/VOSR (仓库副本)
    cands.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "bin", "VOSR"))
    for c2 in cands:
        if os.path.isdir(c2):
            return c2
    return None

def _vosr_inference_script():
    home = _vosr_home()
    if not home:
        return None
    for name in ("inference_vosr_onestep.py", "inference_vosr.py"):
        p = os.path.join(home, name)
        if os.path.isfile(p):
            return p
    return None

def _vosr_ckpt_dir():
    home = _vosr_home()
    if not home:
        return None
    for sub in ("preset/ckpts/VOSR2", "preset/ckpts/VOSR_1.4B_os",
                "preset/ckpts/VOSR_1.4B_ms", "preset/ckpts/VOSR_0.5B_os"):
        d = os.path.join(home, sub.replace("/", os.sep))
        if os.path.isdir(d):
            return d
    return None

def _vosr_python():
    env = os.environ.get("VOSR_PYTHON", "").strip().strip('"')
    if env and os.path.isfile(env):
        return env
    return sys.executable

def _vosr_upscale(frames, scale=4.0, cfg_scale=0.5, infer_steps=1):
    """VOSR 2.0 one-step generative SR. frames [B,H,W,3] float 0..1 CPU."""
    script = _vosr_inference_script()
    ckpt = _vosr_ckpt_dir()
    if not script or not ckpt:
        raise RuntimeError(
            "[BSAI-H3/VOSR] VOSR is not installed. Place the VOSR repo under models/VOSR or set VOSR_HOME, and put weights under preset/ckpts/VOSR2/\n"
            "Download: https://github.com/cswry/VOSR | ComfyUI: https://github.com/ylchen333/ComfyUI-VOSR2")
    home = _vosr_home()
    up = max(2, min(4, int(round(scale))))
    b, h, w, _ = frames.shape
    # VOSR 2.0 DiT 两条约束：forward_flexible 硬性 assert H==W（只支持方形 latent），
    # 且 latent = 像素/8、patch_size=2 -> 像素须为 16 的倍数（507x524 补成 524 后
    # latent 131 不整除 patch -> assert 失败）。
    #   - 小图（fast path，无分块）：补成正方形并 16 对齐，推理后按原比例裁回；
    #   - 大图（latent/VAE 分块）：DiT 每块 latent tile 天然是正方形，整体无需补
    #     正方形，只需最小 16 对齐 —— 旧版补正方形会把 1536x2048 变成 2048x2048，
    #     面积 +33%，是 4096x4096 全图 VAE OOM 的元凶。
    MOD = 16
    tile = 0
    if max(h, w) > 1024:
        tile = 640
        pad_h = (MOD - h % MOD) % MOD
        pad_w = (MOD - w % MOD) % MOD
    else:
        side = max(h, w)
        side += (MOD - side % MOD) % MOD
        pad_h, pad_w = side - h, side - w
    top, left = pad_h // 2, pad_w // 2
    bot, right = pad_h - top, pad_w - left
    # 大图自动分块：VOSR 权重加载即占 ~18.7GB（RTX 5090 Laptop 24GB），全图 VAE
    # encode 4096x4096 还需 ~6GB -> OOM。官方脚本支持 latent 分块（--tile_size，
    # DiT 按 latent tile 前向）与 VAE 分块（--vae_tile_size，encode/decode 按像素
    # tile 高斯混合），峰值显存降到单 tile 级别。短边 > 1024 时自动启用。
    in_dir = tempfile.mkdtemp(prefix="vosr_in_")
    out_dir = tempfile.mkdtemp(prefix="vosr_out_")
    try:
        import cv2
        for i in range(b):
            img = (frames[i].numpy() * 255.0).clip(0, 255).astype(np.uint8)
            if pad_h or pad_w:
                img = cv2.copyMakeBorder(img, top, bot, left, right,
                                         cv2.BORDER_REFLECT_101)
            cv2.imwrite(os.path.join(in_dir, f"frame_{i:05d}.png"),
                        cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        print(f"[BSAI-H3/VOSR] {b} frames {w}x{h} -> VOSR 2.0 (x{up})"
              + (f", tile={tile}/vae1024" if tile else "") + " ...", flush=True)
        t0 = time.time()
        cmd = [_vosr_python(), script, "-c", ckpt, "-i", in_dir, "-o", out_dir,
               "-u", str(up), "--infer_steps", str(infer_steps)]
        if tile:
            # latent 分块：像素 tile 640 -> latent 80（对齐 patch 2）；VAE 分块 1024
            cmd += ["--tile_size", str(tile), "--tile_overlap", "32",
                    "--vae_tile_size", "1024"]
        # onestep 脚本 (inference_vosr_onestep.py) 不支持 --cfg_scale（仅多步版
        # inference_vosr.py 支持）。动态检测脚本源码，避免 argparse 报错导致
        # VOSR 通道必然失败；多步版仍按用户 cfg 设置透传。
        try:
            with open(script, "r", encoding="utf-8", errors="replace") as _f:
                _has_cfg = "--cfg_scale" in _f.read()
        except OSError:
            _has_cfg = True
        if _has_cfg:
            cmd += ["--cfg_scale", str(cfg_scale)]
        proc = subprocess.run(cmd, cwd=home, capture_output=True, text=True,
                              timeout=1800)
        if proc.returncode != 0:
            raise RuntimeError("[BSAI-H3/VOSR] inference failed (exit %s)\n%s" %
                               (proc.returncode, (proc.stderr or "")[-2000:]))
        out_files = sorted(f2 for f2 in os.listdir(out_dir) if f2.endswith(".png"))
        if len(out_files) < b:
            raise RuntimeError(
                "[BSAI-H3/VOSR] not enough output frames: %d/%d (returncode=%s)\n"
                "--- VOSR stdout tail ---\n%s\n--- VOSR stderr tail ---\n%s"
                % (len(out_files), b, proc.returncode,
                   (proc.stdout or "")[-1500:], (proc.stderr or "")[-1500:]))
        out_frames = []
        for i in range(b):
            img = cv2.imread(os.path.join(out_dir, out_files[i]), cv2.IMREAD_COLOR)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            if pad_h or pad_w:
                img = img[top * up: (top + h) * up, left * up: (left + w) * up]
                # 保险：与目标尺寸不一致时校准（正常应恰好等于 h*up x w*up）
                th, tw = h * up, w * up
                if img.shape[0] != th or img.shape[1] != tw:
                    img = cv2.resize(img, (tw, th), interpolation=cv2.INTER_LANCZOS4)
            out_frames.append(torch.from_numpy(img.astype(np.float32) / 255.0))
        dt = time.time() - t0
        print(f"[BSAI-H3/VOSR] done {b} frames in {dt:.1f}s ({b/dt:.1f}fps)", flush=True)
        return torch.stack(out_frames, dim=0)
    finally:
        shutil.rmtree(in_dir, ignore_errors=True)
        shutil.rmtree(out_dir, ignore_errors=True)

def _vosr_dlss_chain(frames, vosr_scale=2, dlss_scale=2,
                     dlss_style="Cinematic", dlss_intensity=1.0,
                     dlss_detail=1.0, dlss_motion=True):
    """VOSR -> DLSS 5 two-stage: VOSR adds details, DLSS amplifies + NR."""
    sr = _vosr_upscale(frames, scale=float(vosr_scale))
    return _dlssnr_upscale(sr, float(dlss_scale), style=dlss_style, preset="Default",
                           intensity=float(dlss_intensity), detail=float(dlss_detail),
                           motion=bool(dlss_motion))


def _vosr_rtx_chain(frames, vosr_scale=2, rtx_scale=2):
    """VOSR -> RTX two-stage（视频推荐流程：先 VOSR 2.0 去模糊生成细节，
    再接 NVIDIA RTX 放大做二次清晰化）。"""
    sr = _vosr_upscale(frames, scale=float(vosr_scale))
    return _rtx_upscale(sr, float(rtx_scale))



# ---------------------------------------------------------------------------
# Main node: video frames -> AI upscaled frames
# ---------------------------------------------------------------------------
def _apply_input_adaptive(input_adaptive, in_short, detail_amount, detail_mode, softness):
    """v2.7.0: UHD 输入自适应（对标 HitPaw Ultra HD 模型：高清输入保守细节、
    低清输入激进重建，避免过度锐化/伪影）。
    返回 (detail_eff, mode_eff, soft_eff, used_label)。"""
    detail_eff, mode_eff, soft_eff = detail_amount, detail_mode, softness
    if input_adaptive == "Auto":
        uhd = in_short >= 720.0
    elif input_adaptive == "UHD Conservative":
        uhd = True
    elif input_adaptive == "HD Enhance":
        uhd = False
    else:
        uhd = None
    if uhd is True:
        # ≥720p: 细节打 6 折且上限 0.35 + 强制 classic(无重建光环) + 柔和度下限 0.15
        detail_eff = min(float(detail_amount) * 0.6, 0.35)
        mode_eff = "classic"
        soft_eff = max(float(softness), 0.15)
        return detail_eff, mode_eff, soft_eff, "UHD Conservative"
    if uhd is False:
        # <720p: 细节增强 1.2 倍(上限 0.6，防生成式引擎叠加 USM 过度锐化/伪影)
        detail_eff = min(float(detail_amount) * 1.2, 0.6)
        return detail_eff, mode_eff, soft_eff, "HD Enhance"
    return detail_eff, mode_eff, soft_eff, "Off"


def _auto_route(images, prefer="Quality", scale=4.0, user_face='Off',
                user_detail=0.5, user_detail_mode='smart', user_adaptive='Auto'):
    """v2.7.0: 模型自动路由（对标 HitPaw VikPea 多模型选择器：General /
    Animation / Portrait / UltraHD / Generative 按需选型）。零新依赖——
    只探测插件已有权重文件 + 抽样人脸检测，返回 (显示名, 参数覆盖 dict, notes)。"""
    notes = []
    base = getattr(folder_paths, "models_dir", "models")
    def has(*ps):
        return os.path.exists(os.path.join(base, *ps))
    H, W = images.shape[1], images.shape[2]
    in_short = float(min(H, W))
    cuda = torch.cuda.is_available()
    # ---- 引擎可用性探测（只查文件，不加载）----
    int8_name = None
    ddir = os.path.join(base, "diffusion_models")
    if os.path.isdir(ddir):
        for f in sorted(os.listdir(ddir)):
            if f.startswith("seedvr2") and f.endswith(".safetensors"):
                int8_name = f
                break
    has_seed_fp8 = has("SEEDVR2", "seedvr2_ema_7b_fp8_e4m3fn_mixed_block35_fp16.safetensors")
    has_flash = has("FlashVSR-v1.1", "diffusion_pytorch_model_streaming_dmd.safetensors")
    has_vosr = False
    vdir = os.path.join(base, "VOSR")
    if os.path.isdir(vdir):
        for root, _, files in os.walk(vdir):
            if any(f.endswith((".safetensors", ".ckpt", ".pth")) for f in files):
                has_vosr = True
                break
    relay_ok = False
    try:
        _relay_pool = _relay_scan_weights()
        relay_ok = any(_relay_pool["wan"].get(s) and _relay_pool["flash"].get(s) for s in (2, 4))
    except Exception:
        relay_ok = False
    anime = None
    for f in ("RealESRGAN_x4plus_anime_6B.pth", "realesr-animevideov3.pth"):
        if has("upscale_models", f):
            anime = f
            break
    # ---- 内容探测：人脸（仅 Portrait 档需要；其余档位不加载 YOLO/onnx 探测，
    # 避免在部分显卡上人脸推理卡死、阻塞引擎选择。非 Portrait 档 face_found 恒为 False）----
    face_found = False
    if prefer == "Portrait":
        try:
            det, _ = _face_models("GFPGANv1.4")
            probe = images[:: max(1, images.shape[0] // 3)][:3]
            fr = (probe.clamp(0, 1).numpy() * 255.0).astype(np.uint8)
            res = det.predict([fr[i] for i in range(len(fr))], conf=0.25, imgsz=1280, verbose=False)
            face_found = any(r.boxes is not None and len(r.boxes) for r in res)
        except Exception as e:
            print(f"[BSAI-H3] auto-route face probe skipped ({e})")
    notes.append("content: " + ("face" if face_found else "no-face") +
                 f", input {int(W)}x{int(H)} ({'HD/UHD' if in_short >= 720 else 'SD'})")
    # ---- 偏好 → 引擎 ----
    over = {}
    if prefer == "Quality":
        if relay_ok and cuda:
            engine = "RelayVSR (one-step Wan VSR)"
            notes.append("engine: RelayVSR one-step Wan VSR (quality priority)")
        elif has_seed_fp8 and cuda:
            engine = "SeedVR2 7B (diffusion video SR)"
            notes.append("engine: SeedVR2 fp8 (diffusion, best quality)")
        elif int8_name and cuda:
            engine = "SeedVR2 7B INT8 (native ComfyUI)"
            notes.append("engine: SeedVR2 INT8 (diffusion, quantized fast)")
        elif has_vosr and cuda:
            engine = "VOSR 2.0 (CVPR2026 generative SR)"
            notes.append("engine: VOSR 2.0 (generative)")
        elif has_flash and cuda:
            engine = "FlashVSR-v1.1 (diffusion video SR)"
            notes.append("engine: FlashVSR-v1.1 (diffusion)")
        else:
            engine = "realesr-general-x4v3.pth"
            notes.append("engine: Real-ESRGAN general (no diffusion weights, speed fallback)")
        # 质量优先选中 INT8 量化扩散时：采样增强补偿量化损失（fp8 走官方默认采样，无需覆盖）
        if engine == "SeedVR2 7B INT8 (native ComfyUI)":
            over["sv2_steps"] = 16
            over["sv2_cfg"] = 1.5
            notes.append("SeedVR2 INT8: sampling boosted to 16 steps/CFG1.5 (quality priority)")
    elif prefer == "Speed":
        engine = "realesr-general-x4v3.pth"
        notes.append("engine: Real-ESRGAN general (speed priority)")
    elif prefer == "Portrait":
        engine = "RealESRGAN_x4plus.pth" if has("upscale_models", "RealESRGAN_x4plus.pth") else "realesr-general-x4v3.pth"
        notes.append("engine: " + engine)
        over["face_restore"] = "CodeFormer"
        over["face_temporal"] = 0.5
        notes.append("post-process: forced CodeFormer face restore + temporal stabilization")
    elif prefer == "Anime":
        engine = anime if anime else "realesr-general-x4v3.pth"
        notes.append("engine: " + (anime or "general (no anime weights, fallback general+smart)"))
        if not anime:
            over["detail_mode"] = "smart"
    else:  # UHD 优先
        engine = "realesr-general-x4v3.pth"
        notes.append("engine: Real-ESRGAN general")
        over["input_adaptive"] = "UHD Conservative"
        notes.append("post-process: UHD conservative detail (anti over-sharpening)")
    # ---- 通用智能补强 ----
    if face_found and user_face == "Off" and prefer != "Portrait":
        over["face_restore"] = "CodeFormer"
        over["face_temporal"] = 0.5
        # 轻修复：CodeFormer 保真 0.45 + 融合 0.55 —— 只补细节、不改脸型，避免“塑料感”
        over["face_fidelity"] = 0.45
        over["face_blend"] = 0.55
        notes.append("face detected -> auto CodeFormer restore (light: fidelity 0.45/blend 0.55) + temporal stabilization")
    if prefer == "Quality" and "input_adaptive" not in over:
        if in_short >= 720:
            over["input_adaptive"] = "UHD Conservative"
            notes.append("HD input -> UHD conservative detail")
        elif in_short < 540:
            over["input_adaptive"] = "HD Enhance"
            notes.append("low-res input -> HD enhanced detail (generative rebuild)")
    return engine, over, notes


# Legacy (pre-i18n) Chinese widget values -> current English values, so workflows
# saved before the UI localization keep working without re-selecting widgets.
_LEGACY_AUTO_PREFER = {"质量优先": "Quality", "速度优先": "Speed", "人像优先": "Portrait",
                       "动漫优先": "Anime", "UHD优先": "UHD"}
_LEGACY_INPUT_ADAPTIVE = {"自动": "Auto", "关": "Off", "UHD 保守档": "UHD Conservative",
                          "HD 增强档": "HD Enhance"}
_LEGACY_DET_BACKEND = {"自动(Auto)": "Auto", "NPU 卸载": "NPU Offload",
                       "GPU1 (YOLOv8)": "GPU1 (YOLOv8)"}
# 旧版标签 -> 英文规范值:
# "小脸增强(CodeFormer)" = 本插件 i18n 前旧中文标签;
# "SmallFace Enhance (CodeFormer)" = BSAI_Premiere_Pro 节点的英文标签(经其
# render/server 路由传入本节点 face_restore, 须同样落入小脸预设分支)
_LEGACY_FACE_RESTORE = {"小脸增强(CodeFormer)": "Small-Face (CodeFormer)",
                        "SmallFace Enhance (CodeFormer)": "Small-Face (CodeFormer)"}
_LEGACY_ENGINE = {
    "自动路由 (按内容/输入推荐)": "Auto Route (content-based)",
    "FlashVSR-v1.1 (扩散视频超分)": "FlashVSR-v1.1 (diffusion video SR)",
    "RelayVSR 4倍 (Wan一步超分)": "RelayVSR (one-step Wan VSR)",
    "RelayVSR (Wan一步超分)": "RelayVSR (one-step Wan VSR)",
    "KandinskySR 2.0 (视频超分)": "KandinskySR 2.0 (auto image/video)",
    "KandinskySR 2.0 (2步视频超分)": "KandinskySR 2.0 (auto image/video)",
    "KandinskySR 2.0 (图像视频自动)": "KandinskySR 2.0 (auto image/video)",
    "SeedVR2 7B (扩散视频超分)": "SeedVR2 7B (diffusion video SR)",
    "SeedVR2 7B INT8 (ComfyUI原生)": "SeedVR2 7B INT8 (native ComfyUI)",
    "DLSS 5 (NVIDIA 神经渲染超分)": "DLSS 5 (NVIDIA neural SR)",
    "VOSR 2.0 (CVPR2026生成式超分)": "VOSR 2.0 (CVPR2026 generative SR)",
    "VOSR 2.0 + DLSS 5 (双引擎完美档)": "VOSR 2.0 + DLSS 5 (dual-engine)",
    "VOSR 2.0 + RTX (视频推荐两级放大)": "VOSR 2.0 + RTX (recommended 2-stage)",
    "Topaz 星光 2.6 (生成式完美档)": "Topaz Starlight 2.6 (generative)",
    "Topaz Astra (生成式)": "Topaz Astra (generative)",
    "Topaz Wonder 3.5 (生成式)": "Topaz Wonder 3.5 (generative)",
    "NVIDIA RTX VSR - 去噪/去模糊 (VFX)": "NVIDIA RTX VSR - Denoise/Deblur (VFX)",
}
_LEGACY_TOPAZ_MODEL = {"星光 2.6": "Starlight 2.6"}


def _validate_bsai_legacy(input_types):
    """Accept legacy (pre-i18n) Chinese combo labels so old workflows still load.

    The dropdown lists are English-only; values saved before the UI localization
    are passed through here and normalized to English at runtime by the _LEGACY_*
    maps. Unlisted inputs keep ComfyUI's default validation.
    """
    legacy_map = {
        "auto_prefer": _LEGACY_AUTO_PREFER,
        "input_adaptive": _LEGACY_INPUT_ADAPTIVE,
        "face_det_backend": _LEGACY_DET_BACKEND,
        "face_restore": _LEGACY_FACE_RESTORE,
        "model_name": _LEGACY_ENGINE,
        "model": _LEGACY_TOPAZ_MODEL,
    }
    if not isinstance(input_types, dict):
        # ComfyUI 传入的是"上游连线类型"（list），不是下拉值；这种情况直接放行，
        # 下拉值的旧版兼容由这里的 _LEGACY_* 映射在运行时做。
        return True
    out = {}
    for key, m in legacy_map.items():
        v = input_types.get(key)
        if isinstance(v, str) and v in m:
            out[key] = True
    return out if out else True


def _as_rgb_frames(t):
    """把 IMAGE 张量裁到 3 通道（[B,H,W,C] 布局）。

    上游偶尔会送来 RGBA（例如带 alpha 的自定义读图节点）：Kandinsky ImageSR 的
    FLUX VAE 第一层 conv 权重是 [128,3,3,3]，4 通道会直接报
    "expected input to have 3 channels, but got 4"。灰度单通道则复制成 3 通道。
    末维明显大于 4（64/1024…）说明不是 HWC 图像，按 LATENT 处理交由上层报错。
    """
    if t.dim() == 3:
        t = t.unsqueeze(0)
    if t.dim() != 4:
        return t
    channels = int(t.shape[-1])
    if t.shape[-1] > 4 and int(t.shape[1]) <= 4:
        raise ValueError(
            "BSAI_H3_Upscale4K: 收到 [B,C,H,W]=%s 的潜空间张量而不是图像，"
            "请把上游改成输出 IMAGE（[B,H,W,3]）。" % (tuple(t.shape),))
    if channels == 3:
        return t
    if channels == 1:
        return t.repeat(1, 1, 1, 3)
    return t[..., :3].contiguous()


def _normalize_image_input(value):
    """把上游送来的输入归一成 IMAGE 张量 [B,H,W,3]。

    本地实测：索引开关（easy anythingIndexSwitch）后面若挂着被 bypass 的节点，
    ComfyUI 的旁路透传会把它第一个类型匹配（"*"）的输入端原样送出，于是本节点
    收到的是 LATENT dict（{"samples": ...}）而不是图像，以前会在深处炸成
    "'dict' object has no attribute 'shape'"。这里提前解包，并给出可操作的报错。
    """
    if value is None:
        raise ValueError(
            "BSAI_H3_Upscale4K: images 输入为空。请检查索引开关指向的分支是否已接入。")
    if isinstance(value, torch.Tensor):
        return _as_rgb_frames(value)
    if isinstance(value, dict):
        for key in ("images", "image", "frames", "pixels", "video"):
            probe = value.get(key)
            if isinstance(probe, torch.Tensor):
                return _as_rgb_frames(probe)
        if any(k in value for k in ("samples", "latent")):
            raise ValueError(
                "BSAI_H3_Upscale4K: 收到的是潜空间(LATENT)而不是图像——"
                "上游「索引开关」当前指向的分支处于 bypass/未启用状态，"
                "旁路透传把该分支的首个 '*' 输入（潜空间）送了过来。"
                "请把开关索引改指向已启用（mode=0）的「二采·视频图像」分支。")
        keys = ", ".join(map(str, list(value.keys())[:6]))
        raise ValueError(
            "BSAI_H3_Upscale4K: 无法从 dict 输入中取出图像（键: %s）。请把上游改为输出 IMAGE 的节点。" % keys)
    if isinstance(value, (list, tuple)):
        frames = []
        for item in value:
            if not isinstance(item, torch.Tensor):
                raise ValueError(
                    "BSAI_H3_Upscale4K: 图像列表中存在非张量元素（%s）。" % type(item).__name__)
            frames.append(item.unsqueeze(0) if item.dim() == 3 else item)
        if not frames:
            raise ValueError("BSAI_H3_Upscale4K: 图像列表为空。")
        return _as_rgb_frames(torch.cat(frames, dim=0) if len(frames) > 1 else frames[0])
    raise ValueError(
        "BSAI_H3_Upscale4K: images 期望 IMAGE 张量，实际收到 %s。" % type(value).__name__)


class BSAI_H3_Upscale4K:
    """Video frame AI super-resolution for MiniMax H3 (pixel domain, extremely fast)."""

    # Third-party diffusion / GPU engine options (prepended to the model list).
    # Each keeps its own weights path unchanged; loaded lazily via wrappers above.
    ENGINE_OPTIONS = {
        "Auto Route (content-based)": "auto",
        "FlashVSR-v1.1 (diffusion video SR)": "flashvsr",
        "RelayVSR (one-step Wan VSR)": "relayvsr",
        "ReCaVSR 2.0 (streaming Wan2.2 VSR)": "recavsr",
        "Steppe 2x (Wan2.1 latent generative SR)": "steppe",
        "KandinskySR 2.0 (auto image/video)": "kandinsky",
        "SeedVR2 7B (diffusion video SR)": "seedvr2",
        "SeedVR2 7B INT8 (native ComfyUI)": "seedvr2_int8",
        "NVIDIA RTX Video Super Res": "rtx",
        "NVIDIA RTX VSR - Denoise/Deblur (VFX)": "rtx_vfx",
        "DLSS 5 (NVIDIA neural SR)": "dlss5",
        "VOSR 2.0 (CVPR2026 generative SR)": "vosr2",
        "VOSR 2.0 + DLSS 5 (dual-engine)": "vosr_dlss",
        "VOSR 2.0 + RTX (recommended 2-stage)": "vosr_rtx",
        # 兼容别名：旧版（v2.11.0 试装版）存盘的工作流里 model_name 是这个字符串，
        # 保留一项以免打开老工作流时下拉项失效；行为与 auto image/video 完全一致。
        "KandinskySR 2.0 (2-step video SR)": "kandinsky",
    }

    # Generative Topaz engine options (prepended to the Real-ESRGAN model list).
    # When selected, the node routes to _topaz_upscale (neuroserver) instead of
    # Real-ESRGAN — single-node "完美档" with our detail/softness/face-restore
    # post-processing still available on top.
    TOPAZ_OPTIONS = {
        "Topaz Starlight 2.6 (generative)": "slp-26",
        "Topaz Astra (generative)": "astra",
        "Topaz Wonder 3.5 (generative)": "wonder-3.5",
    }

    @classmethod
    def INPUT_TYPES(cls):
        # English-only engine options; legacy Chinese labels accepted via
        # VALIDATE_INPUTS and normalized at runtime by _LEGACY_ENGINE.
        models = (list(cls.ENGINE_OPTIONS.keys()) + list(cls.TOPAZ_OPTIONS.keys())
                  + list_available_models())
        steppe_opts = _steppe_model_options()
        return {
            "required": {
                "images": ("IMAGE",),
                # v2.8.1 auto-route preference (only when model_name = auto route).
                # Legacy Chinese labels accepted via VALIDATE_INPUTS and mapped by _LEGACY_AUTO_PREFER.
                "auto_prefer": (["Quality", "Speed", "Portrait", "Anime", "UHD"],
                                {"default": "Quality"}),
                # general-x4v3 default: ~8x faster than x4plus with nearly identical
                # quality (PSNR ~39 dB on test frames). x4plus = max quality, slowest.
                "model_name": (models, {"default": "realesr-general-x4v3.pth"}),
                # Scale supports any value 1.0-8.0 (incl. Topaz-style precise ratios
                # like 2.67 / 3.0): integer multiples of the model run directly,
                # other ratios are super-resolved to the next model integer scale and
                # then resized to the exact target (even-pixel aligned). 4 = 4K class.
                "scale": ("FLOAT", {"default": 4.0, "min": 1.0, "max": 8.0, "step": 0.01}),
                # tile_size=0 => full-image fast path (recommended on RTX 30xx+).
                # Use a positive tile only if you run out of VRAM.
                "tile_size": ("INT", {"default": 0, "min": 0, "max": 2048, "step": 16}),
                "tile_pad": ("INT", {"default": 16, "min": 0, "max": 128, "step": 4}),
                "batch_frames": ("INT", {"default": 4, "min": 1, "max": 128, "step": 1}),
                "use_fp16": ("BOOLEAN", {"default": True}),
                # torch.compile: ~1.6-1.9x faster on fixed-size video frames.
                # One-time compile cost on first run, then cached process-wide.
                "use_compile": ("BOOLEAN", {"default": True}),
                # Temporal consistency: motion-compensated blend with neighbours
                # (Farneback optical flow on LR, GPU warp on SR). 0 = off.
                "temporal_strength": ("FLOAT", {"default": 0.20, "min": 0.0, "max": 0.8, "step": 0.05}),
                # Detail enhancement: separable-Gaussian unsharp mask on SR. 0 = off.
                "detail_amount": ("FLOAT", {"default": 0.50, "min": 0.0, "max": 1.5, "step": 0.05}),
                "detail_radius": ("FLOAT", {"default": 1.8, "min": 0.3, "max": 8.0, "step": 0.1}),
                # Softness (borrowed from Topaz Starlight): after detail USM, blend
                # back a small fraction of a Gaussian-blurred copy to tame overshoot
                # and blocky artifacts. 0 = off, ~0.3 gentle, 1.0 very soft.
                "softness": ("FLOAT", {"default": 0.10, "min": 0.0, "max": 1.0, "step": 0.05}),
                # Face restoration: detects faces (YOLOv8-Face, multi-scale)
                # then regenerates facial structure with GFPGAN / CodeFormer
                # (ONNX, GPU). v2.2.0: small faces get STRONGER restoration
                # (inverted adaptive strength + 2x pre-upscale + lower fidelity),
                # fixing H3's distant small-face blur / deformation.
                # Legacy Chinese label accepted via VALIDATE_INPUTS and mapped by _LEGACY_FACE_RESTORE.
                "face_restore": (["Off", "GFPGANv1.4", "CodeFormer", "Small-Face (CodeFormer)"],
                                 {"default": "Off"}),
                # v2.9.0 face-detection backend: NPU/XPU offload to relieve GPU1.
                # Legacy Chinese labels accepted via VALIDATE_INPUTS and mapped by _LEGACY_DET_BACKEND.
                "face_det_backend": (["Auto", "NPU Offload", "GPU1 (YOLOv8)"],
                                     {"default": "Auto"}),
                # Face detector confidence threshold (lower = more detections,
                # including tiny distant faces; may add false positives).
                # v2.2.0 default 0.15 + multi-scale 1920 re-scan catches small faces.
                "face_det_conf": ("FLOAT", {"default": 0.15, "min": 0.05, "max": 0.95, "step": 0.05}),
                # How strongly the restored face is blended over the original
                # crop. 1.0 = full restore, ~0.70 = balanced (small faces get
                # adaptive strength boost in v2.2.0).
                "face_blend": ("FLOAT", {"default": 0.70, "min": 0.1, "max": 1.0, "step": 0.05}),
                # CodeFormer fidelity (0 = heavy regeneration for badly-broken
                # faces, 1 = preserve original structure/details). v2.2.0
                # default 0.60: small faces auto-push even lower (more rebuild).
                "face_fidelity": ("FLOAT", {"default": 0.60, "min": 0.0, "max": 1.0, "step": 0.05}),
                # Detail rebuild mode: classic = unsharp mask only; smart =
                # unsharp + light local-contrast rebuild (generative-style
                # texture, gated to avoid halos) — reads closer to Topaz /
                # FlashVSR's reconstructed texture.
                "detail_mode": (["classic", "smart"], {"default": "smart"}),
                # v2.7.0 input adaptive (HitPaw Ultra HD-style: conservative detail
                # on high-res input, aggressive rebuild on low-res). Legacy Chinese
                # labels accepted via VALIDATE_INPUTS and mapped by _LEGACY_INPUT_ADAPTIVE.
                "input_adaptive": (["Auto", "Off", "UHD Conservative", "HD Enhance"],
                                   {"default": "Auto"}),
                # v2.7.0 人脸时域稳定（对标 HitPaw portrait_restore 时空对齐）：
                # 跨帧跟踪 + 修复强度参数 EMA，消除“框抖动→强度跳变”闪烁。
                # 0=关(等同 v2.6 行为)；0.5=推荐；1.0=完全跟随历史轨迹。
                "face_temporal": ("FLOAT", {"default": 0.50, "min": 0.0, "max": 1.0, "step": 0.05}),
                # DLSS 5 专属参数（仅当 model_name 选择 DLSS 5 时生效）：
                # style=NR 风格（Cinematic 默认最干净）；intensity/detail 控制
                # 神经渲染叠加强度；motion=光流运动矢量（时序稳定，防闪烁）。
                "dlss_style": (["Cinematic", "Default", "Natural"], {"default": "Cinematic"}),
                "dlss_intensity": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05}),
                "dlss_detail": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05}),
                "dlss_motion": ("BOOLEAN", {"default": True}),
                # RTX VFX 去噪/去模糊专属参数（仅当 model_name 选择
                # "NVIDIA RTX VSR - 去噪/去模糊 (VFX)" 时生效）：
                # 与官方 ComfyUI_Nvidia_VFX_Nodes 的 RTXVideoSuperResolution 同源
                # （nvvfx DENOISE_*/DEBLUR_* 档位，同分辨率清理）。
                # op = 去噪(DENOISE)/去模糊(DEBLUR)；level = 档位强度；
                # strength = 效果强度(0-1)；scale>1 时清理后自动 RTX ULTRA 放大。
                "rtx_vfx_op": (["Denoise", "Deblur"], {"default": "Denoise"}),
                "rtx_vfx_level": (["LOW", "MEDIUM", "HIGH", "ULTRA"], {"default": "ULTRA"}),
                "rtx_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05}),
                # VOSR 2.0 专属参数
                "vosr_cfg": ("FLOAT", {"default": 0.5, "min": -2.0, "max": 2.0, "step": 0.1}),
                "vosr_steps": ("INT", {"default": 1, "min": 1, "max": 25, "step": 1}),
                # VOSR+DLSS串联时的各自倍率
                "vosr_scale": ("INT", {"default": 2, "min": 2, "max": 4, "step": 1}),
                "dlss_chain_scale": ("INT", {"default": 2, "min": 1, "max": 3, "step": 1}),
                "rtx_chain_scale": ("INT", {"default": 2, "min": 1, "max": 3, "step": 1}),
                # SeedVR2 7B INT8 (ComfyUI 原生) 专属参数：走 ComfyUI 官方 NaDiT
                # 采样链（comfy.sample.sample），对齐官方 KSampler 配置。
                # 权重自动查找：diffusion_models/seedvr2_7b_int8_convrot.safetensors
                # (INT8 优先) → 其它 seedvr2_*.safetensors → SEEDVR2/；VAE 自动查找
                # SEEDVR2/ → vae/seedvr2_ema_vae_fp16.safetensors → vae/ema_vae_fp16。
                "sv2_steps": ("INT", {"default": 12, "min": 1, "max": 100, "step": 1}),
                "sv2_cfg": ("FLOAT", {"default": 1.2, "min": 0.0, "max": 10.0, "step": 0.1}),
                "sv2_sampler": (["euler", "dpmpp_2m", "dpmpp_2m_sde", "ddim", "uni_pc"], {"default": "euler"}),
                "sv2_scheduler": (["normal", "karras", "simple", "sgm_uniform"], {"default": "normal"}),
                "sv2_color": (["lab", "wavelet", "adain", "none"], {"default": "lab"}),
                # FlashVSR 抗鬼影：扩散视频超分的时序注意力会在运动物体上
                # 产生帧间内容泄漏（转头多脸、身体轮廓拖影等）。
                # 使用结构-纹理分层混合：结构层（大轮廓/形状）强力用原图压制
                # 鬼影，纹理层（细节/肌理）轻度混合以保留 FlashVSR 细节。
                # 值越高鬼影越少，细节相应减少。0=纯FlashVSR，0.4=推荐。
                "flashvsr_anti_ghost": ("FLOAT", {"default": 0.40, "min": 0.0, "max": 1.0, "step": 0.05}),
                # RelayVSR 专属参数（仅当 model_name 选择 RelayVSR 时生效）：
                # Wan 主干 + Flash 解码器按倍率配对，权重目录见 _relayvsr_upscale 注释。
                # weights: Auto 按 scale 自动选档（>=3 用 x4，否则 x2），可手动锁定 x2/x4；
                # detail : Flash 解码器细节强度，1.0 = 完整模型输出（对标官方 VSR Decode）。
                "relay_weights": (["Auto (by scale)", "x2 (LightX2V)", "x4"], {"default": "Auto (by scale)"}),
                "relay_detail": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01}),
                # ReCaVSR 专属参数（仅当 model_name 选择 ReCaVSR 时生效）：
                # color_fix: 色彩对齐输入（none / adain / wavelet）；
                # kernels  : fast=CUDA 融合核（需 CUDA，否则自动退回 exact）；
                # kv_offload: 显存紧张时把滚动注意力历史放到 RAM。
                "recav_color_fix": (["none", "adain", "wavelet"], {"default": "none"}),
                "recav_kernels": (["fast", "exact"], {"default": "fast"}),
                "recav_kv_offload": ("BOOLEAN", {"default": False}),
                # KandinskySR 2.0 专属参数（仅当 model_name 选择 KandinskySR 时生效）：
                # 权重目录见 _kandinsky_upscale 注释（models/*/kandinsky-sr/）。
                # kand_mode      : Auto 按输入帧数分流（1 帧 = ImageSR 1 步，多帧 = VideoSR 2 步），
                #                  也可手动锁定“图像 / 视频”；
                # kand_native    : Auto 按 scale 选档（<=2.05 用 x2，<=2.7 用 x2.25，其余 x4），
                #                  也可手动锁定原生倍率（图像只有 x2 / x4）；
                # kand_creativity: 图像路线细节创造强度 0-8（4 = 官方默认）；
                # kand_kernels   : fast = Triton 融合核（快），exact = 参考实现逐位对齐；
                # kand_stitch    : 视频路线拼接方式（pixels 逐块解码融合 / latent 先融潜变量）；
                # kand_window    : 视频单窗帧数（1+8k，361 ≈ 15s@24fps）。
                "kand_mode": (["Auto", "图像", "视频"], {"default": "Auto"}),
                "kand_native": (["Auto", "x2", "x2.25", "x4"], {"default": "Auto"}),
                "kand_steps": ("INT", {"default": 2, "min": 2, "max": 10, "step": 1}),
                "kand_tiles_batch": ("INT", {"default": 1, "min": 1, "max": 16, "step": 1}),
                "kand_overlap": ("FLOAT", {"default": 0.20, "min": 0.0, "max": 0.9, "step": 0.05}),
                "kand_use_lu": ("BOOLEAN", {"default": True}),
                "kand_creativity": ("INT", {"default": 4, "min": 0, "max": 8, "step": 1}),
                "kand_kernels": (["fast", "exact"], {"default": "fast"}),
                "kand_stitch": (["pixels", "latent"], {"default": "pixels"}),
                "kand_window": ("INT", {"default": 361, "min": 17, "max": 505, "step": 8}),
                "kand_fps": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 120.0, "step": 0.01}),
                # Steppe 生成式潜空间超分专属参数（仅当 model_name 选择 Steppe 时生效）：
                # 权重：models/latent_upscale_models/steppe_wan_2_1_*.safetensors；
                # 内部走 Wan 2.1 VAE 编码 -> 1 步蒸馏潜空间放大 -> 解码，像素进像素出。
                # steppe_model   : 具体档位（200M 1 步默认 / 20M 轻量 / 200M base 多步）；
                # steppe_temporal: True = 顺带 2x 智能补帧（帧数 B -> 2B-1，Wan 模型支持）；
                # steppe_hff     : 细节/锐度目标 0..1，-1 = 模型自定；
                # steppe_guidance: 1 步模型蒸馏引导（1 = 关，2 也可），base 模型为 CFG；
                # steppe_steps   : base 模型采样步数，0 = 模型推荐（1 步模型忽略）。
                "steppe_model": (steppe_opts, {"default": steppe_opts[0]}),
                "steppe_temporal": ("BOOLEAN", {"default": False}),
                "steppe_hff": ("FLOAT", {"default": 0.9, "min": -1.0, "max": 1.0, "step": 0.01}),
                "steppe_guidance": ("FLOAT", {"default": 1.0, "min": 1.0, "max": 8.0, "step": 0.1}),
                "steppe_steps": ("INT", {"default": 0, "min": 0, "max": 200, "step": 1}),
                "steppe_seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFFFFFFFFFF}),
            },
        }

    @classmethod
    def VALIDATE_INPUTS(cls, input_types, model_name=None, auto_prefer=None,
                        input_adaptive=None, face_restore=None, face_det_backend=None,
                        model=None, kand_mode=None, kand_native=None, kand_steps=None,
                        kand_tiles_batch=None, kand_overlap=None, kand_window=None,
                        kand_creativity=None):
        """放行旧版工作流存下的下挂值。

        这些档位在历史版本里有过不同的选项枚举 / 数值范围（例如 kand_native 存的是整数 2、
        kand_tiles_batch 存 0、kand_overlap 存 1.0、kand_steps 存 1、model_name 存旧显示名）。
        默认校验会因为"不在列表 / 低于下限"把整条 prompt 丢弃；这里把这些档位的校验接过来，
        统一在运行时归一到合法取值（见 _kandinsky_upscale 开头的 clamp）。
        """
        return _validate_bsai_legacy(input_types)

    RETURN_TYPES = ("IMAGE", "INT", "INT", "FLOAT", "STRING")
    RETURN_NAMES = ("IMAGE", "width", "height", "scale_used", "info")
    FUNCTION = "upscale"
    CATEGORY = "BSAI/H3"
    DESCRIPTION = (
        "AI video super-resolution (pixel domain) for H3: a unified multi-engine node.\n"
        "  • Real-ESRGAN fast tier: general-x4v3 / x4plus, optical-flow temporal + multi-scale detail + face restore\n"
        "  • FlashVSR-v1.1 / SeedVR2 7B: diffusion video SR (own weight paths unchanged)\n"
        "  • RelayVSR (one-step Wan VSR, RelayVSR + LightX2V x2 weights): Wan keyframe trunk + Flash\n"
        "    per-frame decoder on ComfyUI's native chain (models/diffusion_models/RelayVSR + models/vae),\n"
        "    no external RelayVSR node pack needed; x2/x4 auto-paired by safetensors metadata\n"
        "  • ReCaVSR 2.0 (streaming Wan2.2 VSR): one-step streaming Wan2.2 VSR, weights in models/recavsr\n"
        "  • KandinskySR 2.0 (Kandinsky 6.0 Video SR 2.0): official kandinsky6-sr node pack pipeline\n"
        "    (SR DiT + KVAE + optional latent upscaler), 2-step distilled π-Flow, native 2x/2.25x/4x,\n"
        "    weights in models/diffusion_models/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers/\n"
        "  • NVIDIA RTX Video Super Res: nvidia-vfx GPU SR (no model files)\n"
        "  • DLSS 5 (NVIDIA neural-render SR): DLSS SR + Neural Rendering, RTX hardware SR,\n"
        "    driven by the video2dlssnr pipeline (needs exe + nvngx_dlss.dll + nvngx_dlssnr.dll)\n"
        "  • VOSR 2.0 (CVPR 2026 generative SR): DiT generative image SR, completes detail texture\n"
        "  • VOSR 2.0 + DLSS 5 dual engine: VOSR detail -> DLSS hardware upscale (quality + speed)\n"
        "  • VOSR 2.0 + RTX dual engine (recommended 2-stage for video): VOSR deblur -> RTX re-sharpen\n"
        "  • Topaz generative tier: Starlight 2.6 / Astra / Wonder 3.5 neural engine (local ComfyUI/models/Topaz_Engine),\n"
        "    Topaz-grade face detail and texture in a single node; detail/softness/face_restore still stack on top.\n"
        "    Wonder 3.5 = Topaz Photo image model (neuroserver/ engine, weights in Topaz Labs LLC/.../models/neuroserver/wonder-all),\n"
        "    video input is processed frame by frame (slower, ~1 min/frame @512px).\n"
        "Unified multi-engine video super-resolution node: Real-ESRGAN fast tier, "
        "FlashVSR / SeedVR2 / RelayVSR (one-step Wan VSR) diffusion tiers (own weight paths), "
        "NVIDIA RTX VSR, and Topaz generative tier (Starlight 2.6 / Astra / Wonder 3.5), "
        "all with our post-processing on top."
    )
    @_cudnn_fast
    def upscale(self, **kw):
        g = kw.get
        images = _normalize_image_input(g("images"))
        model_name = g("model_name")
        scale = g("scale", 4.0)
        tile_size = g("tile_size", 0)
        tile_pad = g("tile_pad", 16)
        batch_frames = g("batch_frames", 4)
        use_fp16 = g("use_fp16", True)
        use_compile = g("use_compile", True)
        temporal_strength = g("temporal_strength", 0.2)
        detail_amount = g("detail_amount", 0.5)
        detail_radius = g("detail_radius", 1.8)
        softness = g("softness", 0.1)
        face_restore = g("face_restore", 'Off')
        face_restore = _LEGACY_FACE_RESTORE.get(face_restore, face_restore)
        face_det_backend_raw = g("face_det_backend", 'Auto')
        face_det_backend_raw = _LEGACY_DET_BACKEND.get(face_det_backend_raw, face_det_backend_raw)
        face_det_conf = g("face_det_conf", 0.25)
        face_blend = g("face_blend", 0.65)
        face_fidelity = g("face_fidelity", 0.75)
        face_temporal = g("face_temporal", 0.50)
        detail_mode = g("detail_mode", 'smart')
        input_adaptive = g("input_adaptive", 'Auto')
        input_adaptive = _LEGACY_INPUT_ADAPTIVE.get(input_adaptive, input_adaptive)
        auto_prefer = g("auto_prefer", 'Quality')
        auto_prefer = _LEGACY_AUTO_PREFER.get(auto_prefer, auto_prefer)
        model_name = _LEGACY_ENGINE.get(model_name, model_name)
        dlss_style = g("dlss_style", 'Cinematic')
        dlss_intensity = g("dlss_intensity", 1.0)
        dlss_detail = g("dlss_detail", 1.0)
        dlss_motion = g("dlss_motion", True)
        rtx_vfx_op = g("rtx_vfx_op", 'Denoise')
        rtx_vfx_op = {"去噪": "Denoise", "去模糊": "Deblur"}.get(rtx_vfx_op, rtx_vfx_op)
        rtx_vfx_level = g("rtx_vfx_level", 'ULTRA')
        rtx_strength = g("rtx_strength", 1.0)
        flashvsr_anti_ghost = g("flashvsr_anti_ghost", 0.30)
        t0 = time.time()
        # Free GPU VRAM before upscaling: H3 diffusion model (~20GB) may still
        # be resident from the previous generation node, which causes OOM when
        # we stage 4K video frames for softness/detail passes.
        try:
            model_management.unload_all_models()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()
        except Exception:
            pass
        auto_notes = []
        over = {}
        if model_name in self.ENGINE_OPTIONS and self.ENGINE_OPTIONS[model_name] == "auto":
            resolved, over, auto_notes = _auto_route(
                images, prefer=auto_prefer, scale=float(scale),
                user_face=face_restore, user_detail=detail_amount,
                user_detail_mode=detail_mode, user_adaptive=input_adaptive)
            model_name = resolved
            if "detail_amount" in over:
                detail_amount = over["detail_amount"]
            if "detail_mode" in over:
                detail_mode = over["detail_mode"]
            if "input_adaptive" in over:
                input_adaptive = over["input_adaptive"]
            if "face_restore" in over:
                face_restore = over["face_restore"]
            if "face_temporal" in over:
                face_temporal = over["face_temporal"]
            if "face_fidelity" in over:
                face_fidelity = over["face_fidelity"]
            if "face_blend" in over:
                face_blend = over["face_blend"]
            if "sv2_steps" in over:
                pass  # 由 seedvr2_int8 分支消费（见下）

        _engine = self.ENGINE_OPTIONS.get(model_name)
        _is_topaz = model_name in self.TOPAZ_OPTIONS

        # 这两个变量只有 Real-ESRGAN 分支会自己赋值，其它引擎分支（RelayVSR /
        # FlashVSR / SeedVR2 / RTX / DLSS5 / VOSR / Topaz）走完整个 if-elif 链后
        # 后面的时域 pass 仍要读它们，必须先兜底初始化，否则 UnboundLocalError。
        lr_np = None
        pre_flows = None

        if _engine == "flashvsr":
            # --- FlashVSR-v1.1 diffusion path -------------------------------
            out = _flashvsr_upscale(images, scale, anti_ghost=float(flashvsr_anti_ghost))
            eff_scale = float(out.shape[1] / float(images.shape[1]))
            temporal_strength = 0.0  # engine handles temporal consistency
            lr_np = None
        elif _engine == "relayvsr":
            # --- RelayVSR 一步蒸馏 Wan VSR（关键帧主干 + Flash 逐帧解码）---------
            # 引擎自带时序一致性与细节重建，本插件的光流时序 pass 跳过；
            # detail / softness / face_restore 仍可叠加微调。
            relay_weights = g("relay_weights", "Auto (by scale)")
            relay_detail = g("relay_detail", 1.0)
            out = _relayvsr_upscale(
                images, float(scale), weights=relay_weights, detail=float(relay_detail),
            )
            eff_scale = float(out.shape[1] / float(images.shape[1]))
            temporal_strength = 0.0
            lr_np = None
        elif _engine == "recavsr":
            # --- ReCaVSR 2.0 流式 Wan2.2 VSR（厂商 vendor 适配器，IMAGE 批次进出）---
            # 引擎自带时序一致性与逐块流式解码，本插件光流时序 pass 跳过；
            # detail / softness / face_restore 仍可叠加微调。
            out = _recavsr_upscale(
                images, float(scale),
                color_fix=g("recav_color_fix", "none"),
                seed=42, kernels=g("recav_kernels", "fast"),
                kv_offload=bool(g("recav_kv_offload", False)),
            )
            eff_scale = float(out.shape[1] / float(images.shape[1]))
            temporal_strength = 0.0
            lr_np = None
        elif _engine == "steppe":
            # --- Steppe 生成式潜空间超分（内置；像素进像素出，可选 2x 补帧）------
            # Wan 2.1 VAE 编码 -> 1 步蒸馏潜空间生成细节 -> 解码，无二次采样；
            # 补帧与细节引擎自带时序一致性，本插件光流时序 pass 跳过；
            # detail / softness / face_restore 仍可叠加微调（默认建议 detail=0）。
            out = _steppe_upscale(
                images, float(scale),
                temporal=bool(g("steppe_temporal", False)),
                hff=float(g("steppe_hff", 0.9)),
                guidance=float(g("steppe_guidance", 1.0)),
                steps=int(g("steppe_steps", 0)),
                seed=int(g("steppe_seed", 0)),
                model_name=str(g("steppe_model", "")),
            )
            eff_scale = float(out.shape[1] / float(images.shape[1]))
            temporal_strength = 0.0
            lr_np = None
        elif _engine == "kandinsky":
            # --- KandinskySR 2.0（图像 1 步 / 视频 2 步蒸馏，按输入自动分流）----
            # 图像路线：ImageSR 2.0 + FLUX VAE（ae.safetensors）
            # 视频路线：VideoSR 2.0 + KVAE + x2/x4 潜空间放大器（2 步 π-Flow）
            # 两条路线都自带分块与时序处理，本插件光流时序 pass 跳过；
            # detail / softness / face_restore 仍可叠加微调。
            out = _kandinsky_upscale(
                images, float(scale),
                native=g("kand_native", "Auto"),
                mode=g("kand_mode", "Auto"),
                steps=int(g("kand_steps", 2)),
                tiles_batch=int(g("kand_tiles_batch", 1)),
                overlap=float(g("kand_overlap", 0.2)),
                use_lu=bool(g("kand_use_lu", True)),
                fps=float(g("kand_fps", 24.0)),
                seed=42,
                creativity=int(g("kand_creativity", 4)),
                kernels=g("kand_kernels", "fast"),
                stitch=g("kand_stitch", "pixels"),
                window_frames=int(g("kand_window", 361)),
            )
            eff_scale = float(out.shape[1] / float(images.shape[1]))
            temporal_strength = 0.0
            lr_np = None
        elif _engine == "seedvr2":
            # --- SeedVR2 7B diffusion path ----------------------------------
            out = _seedvr2_upscale(images, scale)
            eff_scale = float(out.shape[1] / float(images.shape[1]))
            temporal_strength = 0.0
            lr_np = None
        elif _engine == "seedvr2_int8":
            # --- SeedVR2 7B INT8 (ComfyUI 原生链) path ----------------------
            sv2_steps = g("sv2_steps", 12)
            sv2_cfg = g("sv2_cfg", 1.2)
            sv2_sampler = g("sv2_sampler", "euler")
            sv2_scheduler = g("sv2_scheduler", "normal")
            sv2_color = g("sv2_color", "lab")
            if "sv2_steps" in over:  # 质量优先档采样增强（补偿 INT8 量化损失）
                sv2_steps = int(over["sv2_steps"])
            if "sv2_cfg" in over:
                sv2_cfg = float(over["sv2_cfg"])
            out = _seedvr2_native_upscale(
                images, float(scale), seed=42,
                steps=int(sv2_steps), cfg=float(sv2_cfg),
                sampler_name=sv2_sampler, scheduler=sv2_scheduler,
                color_correction=sv2_color,
            )
            eff_scale = float(out.shape[1] / float(images.shape[1]))
            temporal_strength = 0.0
            lr_np = None
        elif _engine == "rtx":
            # --- NVIDIA RTX Video Super Resolution path ---------------------
            # ComfyUI-Yuan-Tool 未安装时自动降级到 SeedVR2，避免整个 workflow 崩
            try:
                out = _rtx_upscale(images, scale)
            except Exception as _e:
                print("[BSAI-H3-upscale-4K] RTX VSR unavailable (%s), falling back to SeedVR2" % _e)
                out = _seedvr2_native_upscale(
                    images, float(scale), seed=42,
                    steps=int(g("sv2_steps", 12)),
                    cfg=float(g("sv2_cfg", 1.2)),
                    sampler_name=g("sv2_sampler", "euler"),
                    scheduler=g("sv2_scheduler", "normal"),
                    color_correction=g("sv2_color", "lab"),
                )
            eff_scale = float(out.shape[1] / float(images.shape[1]))
            temporal_strength = 0.0
            lr_np = None
        elif _engine == "rtx_vfx":
            # --- NVIDIA RTX VFX 去噪/去模糊（官方 DENOISE_*/DEBLUR_* 档位）----
            # 同分辨率清理，scale>1 时清理后自动 RTX ULTRA 放大；
            # 不可用时与 RTX 分支一致降级到 SeedVR2，避免 workflow 崩。
            try:
                out = _rtx_vfx_upscale(
                    images, scale,
                    op=str(rtx_vfx_op), level=str(rtx_vfx_level),
                    strength=float(rtx_strength),
                )
            except Exception as _e:
                print("[BSAI-H3-upscale-4K] RTX VFX denoise/deblur unavailable (%s), falling back to SeedVR2" % _e)
                out = _seedvr2_native_upscale(
                    images, float(scale), seed=42,
                    steps=int(g("sv2_steps", 12)),
                    cfg=float(g("sv2_cfg", 1.2)),
                    sampler_name=g("sv2_sampler", "euler"),
                    scheduler=g("sv2_scheduler", "normal"),
                    color_correction=g("sv2_color", "lab"),
                )
            eff_scale = float(out.shape[1] / float(images.shape[1]))
            temporal_strength = 0.0
            lr_np = None
        elif _engine == "dlss5":
            # --- DLSS 5 (Super Resolution + Neural Rendering) path ----------
            # DLSS NR 自带时序（光流运动矢量），我们的光流时序 pass 跳过；
            # 后续 detail / softness / face_restore 仍可叠加微调。
            out = _dlssnr_upscale(
                images, float(scale),
                style=dlss_style, preset="Default", intensity=float(dlss_intensity),
                detail=float(dlss_detail), motion=bool(dlss_motion),
                skin=0.0, color=0.0,  # 视频实测：保留肌理、避免皮肤油腻
            )
            eff_scale = float(out.shape[1] / float(images.shape[1]))
            temporal_strength = 0.0
            lr_np = None
        elif _engine == "vosr2":
            # --- VOSR 2.0 (CVPR 2026 generative SR) path -------------------
            vosr_cfg = g("vosr_cfg", 0.5)
            vosr_steps = g("vosr_steps", 1)
            out = _vosr_upscale(images, scale=float(scale),
                                cfg_scale=float(vosr_cfg), infer_steps=int(vosr_steps))
            eff_scale = float(out.shape[1] / float(images.shape[1]))
            temporal_strength = 0.0
            lr_np = None
        elif _engine == "vosr_dlss":
            # --- VOSR 2.0 -> DLSS 5 two-stage pipeline ---------------------
            vosr_scale = g("vosr_scale", 2)
            dlss_chain_scale = g("dlss_chain_scale", 2)
            out = _vosr_dlss_chain(
                images, vosr_scale=int(vosr_scale), dlss_scale=int(dlss_chain_scale),
                dlss_style=dlss_style, dlss_intensity=float(dlss_intensity),
                dlss_detail=float(dlss_detail), dlss_motion=bool(dlss_motion),
            )
            eff_scale = float(out.shape[1] / float(images.shape[1]))
            temporal_strength = 0.0
            lr_np = None
        elif _engine == "vosr_rtx":
            # --- VOSR 2.0 -> RTX 两级放大（视频推荐：先 VOSR 去模糊，再接 RTX 二次清晰化）--
            vosr_scale = g("vosr_scale", 2)
            rtx_chain_scale = g("rtx_chain_scale", 2)
            out = _vosr_rtx_chain(
                images, vosr_scale=int(vosr_scale), rtx_scale=int(rtx_chain_scale),
            )
            eff_scale = float(out.shape[1] / float(images.shape[1]))
            temporal_strength = 0.0
            lr_np = None
        elif _is_topaz:
            # --- Topaz generative engine path (生成式完美档) -------------------
            # Routes to _topaz_upscale (neuroserver, Starlight 2.6 / Astra).
            # Topaz engine already does temporal consistency, so our optical-flow
            # temporal pass is skipped; detail/softness/face-restore still apply.
            model_id = self.TOPAZ_OPTIONS[model_name]
            topaz_scale = min(float(scale), 4.0)  # engine supports up to 4x
            frames = (images * 255.0).clamp(0, 255).cpu().numpy().astype(np.uint8)
            out_np = _topaz_upscale(frames, fps=24, scale=topaz_scale,
                                     strength=1.0, max_gpu_mem=14.0, qp=14,
                                     model_id=model_id)
            out = torch.from_numpy(out_np.astype(np.float32) / 255.0)
            eff_scale = float(out.shape[1] / float(images.shape[1]))
            temporal_strength = 0.0  # engine handles temporal consistency
            lr_np = None
        else:
            # --- Real-ESRGAN classic path ---------------------------------------
            path = ensure_model(model_name)
            if use_compile and torch.cuda.is_available():
                model = _load_model_compiled(path, use_fp16)
            else:
                model = _load_model(path, use_fp16)
            scale = float(scale)
            ms = int(model.scale)

            # keep the original LR frames around (needed by the temporal pass for flow)
            lr_np = None
            pre_flows = None
            if temporal_strength > 0 and _HAS_CV2 and images.shape[0] > 1:
                lr_np = np.ascontiguousarray(images.float().numpy(), dtype=np.float32)
                # 光流一次算好就把原图缓存释放：4K 长片这份原图约 9 GB，
                # 会和 30+ GB 的超分结果同时占内存，63 GB 机器撑不住。
                pre_flows = _compute_flow_pairs(lr_np)
                lr_np = None
            else:
                temporal_strength = 0.0  # 单帧（或无 cv2）无光流可用，时域一致性跳过

            # --- scale plan (Topaz-style arbitrary ratios) -------------------------
            # Super-resolve to the smallest model-integer power >= requested scale,
            # then (only if the ratio is not an exact model multiple) precisely resize
            # to the target with even-pixel alignment.
            n = 0
            sr = 1.0
            while sr < scale - 1e-6:
                sr *= ms
                n += 1
            out = images
            for _ in range(max(1, n)):
                out = _upscale_batch(model, out, tile_size, tile_pad, batch_frames)
            if abs(sr - scale) > 1e-3:
                in_h, in_w = images.shape[1], images.shape[2]
                th = int(round(in_h * scale)); tw = int(round(in_w * scale))
                th += th % 2; tw += tw % 2
                out = F.interpolate(out.permute(0, 3, 1, 2), size=(th, tw),
                                    mode="bilinear", align_corners=False)
                out = out.permute(0, 2, 3, 1).contiguous()
            eff_scale = float(out.shape[1] / float(images.shape[1]))

        # v2.7.0 UHD 输入自适应：按输入分辨率决定保守/激进细节（对标 Ultra HD）
        in_short = float(min(images.shape[1], images.shape[2]))
        detail_eff, mode_eff, soft_eff, adaptive_used = _apply_input_adaptive(
            input_adaptive, in_short, detail_amount, detail_mode, softness)
        # Temporal consistency (motion-compensated neighbour blend) + detail USM
        # Clean VRAM before GPU post-processing (FlashVSR may leave fragmented memory)
        if torch.cuda.is_available():
            import gc as _gc
            _gc.collect(); torch.cuda.empty_cache(); torch.cuda.synchronize()
        t_td = time.time()
        print(f"[BSAI-H3-upscale] post-processing: detail={detail_eff:.2f}, soft={soft_eff:.2f}, temporal={temporal_strength:.2f}...")
        out = _video_temporal_detail(out, lr_np, temporal_strength, detail_eff,
                                     detail_radius, eff_scale, mode_eff,
                                     flows=pre_flows)
        td_elapsed = time.time() - t_td
        print(f"[BSAI-H3-upscale] detail+temporal done in {td_elapsed:.1f}s")

        # Softness (Topaz-style) — GPU, chunked so a 4K/long batch never stages
        # the whole sequence on the GPU (or copies it whole on CPU) at once.
        if soft_eff > 0 and torch.cuda.is_available():
            out = _soften_chunked(out, soft_eff)

        # Face restoration (small / distant broken faces) - optional, on the SR frames
        t_fr = time.time()
        if face_restore != "Off":
            fr_mode = face_restore
            fr_conf = face_det_conf
            fr_blend = face_blend
            fr_fid = face_fidelity
            if face_restore == "Small-Face (CodeFormer)":
                # small-face preset: lower det threshold to catch tiny faces, but
                # KEEP blend moderate and fidelity high to prevent frame-to-frame
                # ghosting/flicker caused by aggressive generative restoration.
                # v2.3.2: blend cap lowered 0.80->0.45, fidelity floor raised 0.40->0.75.
                # v2.x fix: conf floor raised 0.12->0.20 + added aspect-ratio filter
                # to eliminate body-part false positives that cause full-body halos.
                fr_mode = "CodeFormer"
                fr_conf = min(0.20, float(face_det_conf))
                fr_blend = min(0.45, float(face_blend))
                fr_fid = max(0.75, float(face_fidelity))
            out, _ = _face_restore_frames(out, fr_mode, fr_conf, fr_blend, fr_fid,
                                         temporal=float(face_temporal),
                                         det_backend=_map_det_backend(face_det_backend_raw))
        fr_elapsed = time.time() - t_fr

        bh, bw = out.shape[1], out.shape[2]
        elapsed = time.time() - t0
        info = (
            f"model: {model_name} (eff_scale={eff_scale:.2f}x) | "
            f"output: {bw}x{bh} | "
            f"fp16: {use_fp16} | compile: {use_compile} | tile: {tile_size} pad:{tile_pad} | "
            f"temporal: {temporal_strength} | detail: {detail_amount}@{detail_radius} "
            f"({detail_mode}) | "
            f"softness: {softness} | "
            f"face: {face_restore} (conf={face_det_conf}, blend={face_blend}, fid={face_fidelity}, temporal={face_temporal}) | "
            f"frames: {images.shape[0]} | time: {elapsed:.2f}s "
            f"(temporal+detail: {td_elapsed:.2f}s, face: {fr_elapsed:.2f}s) | "
            f"adaptive: {adaptive_used} (in_short={in_short:.0f}px) | "
            f"device: {'cuda' if torch.cuda.is_available() else 'cpu'}"
        )
        if auto_notes:
            info = info + " | auto-route: " + "; ".join(auto_notes)
        return (out, bw, bh, float(eff_scale), info)


# ===========================================================================
# Learned H3 latent upscaler (3D conv network)
# ---------------------------------------------------------------------------
# 方法借鉴自 Comfyui_Minimax_h3_latent_Upscaler (LBH-123-AI)：用训练好的 3D
# 卷积网络在 24 通道 H3 VAE latent 空间放大（比双线性/双三次插值更干净，可配合
# H3 第二遍采样精修）。仅借鉴方法，不包含任何第三方权重；模型文件由用户放入
# ComfyUI/models/latent_upscale_models/（如 minimax_h3_latent_upscaler_3d_fp16.safetensors）。
# 实现为 torch 原生（零 einops 依赖），推理时自动检测网络结构并加载权重。
# ===========================================================================
import glob
import re

_LATENT_UPSCALE_FOLDER = "latent_upscale_models"
if _LATENT_UPSCALE_FOLDER not in folder_paths.folder_names_and_paths:
    folder_paths.add_model_folder_path(
        _LATENT_UPSCALE_FOLDER,
        os.path.join(folder_paths.models_dir, _LATENT_UPSCALE_FOLDER),
    )

# 24-channel Minimax H3 latent normalization stats (from the upscaler's training code).
_LATENTS_MEAN = [0.858090341091156, -0.9606591463088989, 1.0661640167236328, -0.5090325474739075,
                 -0.2727581858634949, -1.3675414323806763, -0.2553254961967468, -0.26907554268836975,
                 -0.5376840829849243, -0.0464097298681736, 0.6657370328903198, 0.19690127670764923,
                 -0.5460608005523682, -0.4035342037677765, -0.23683024942874908, 0.25928452610969543,
                 -0.30133944749832153, 0.211341992020607, -1.1206848621368408, 0.3581933379173279,
                 -0.04225143790245056, 0.2604829967021942, 0.22864092886447906, 0.7056031823158264]
_LATENTS_STD = [1.2223774194717407, 1.2767263650894165, 1.6831774711608887, 1.7549455165863037,
                1.5636216402053833, 2.194143533706665, 0.9653137922286987, 1.0569885969161987,
                0.841948926448822, 0.7729952931404114, 1.8955937623977661, 0.946841835975647,
                0.7996809482574463, 0.44988900423049927, 0.7197399735450745, 0.6936293244361877,
                2.961095094680786, 2.7694199085235596, 3.0496184825897217, 2.1088054180145264,
                3.276226282119751, 3.1627357006073, 2.2816812992095947, 2.6127843856811523]


def _latent_norm_tensors(device, dtype):
    mean = torch.tensor(_LATENTS_MEAN, dtype=dtype, device=device).view(1, -1, 1, 1, 1)
    std = torch.tensor(_LATENTS_STD, dtype=dtype, device=device).view(1, -1, 1, 1, 1)
    return mean, std


def _gn3d(channels):
    return nn.GroupNorm(32, channels)


def _zero_mod3d(module):
    for p in module.parameters():
        p.detach().zero_()
    return module


class _Attn3D(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.norm = _gn3d(c)
        self.q = nn.Conv3d(c, c, 1)
        self.k = nn.Conv3d(c, c, 1)
        self.v = nn.Conv3d(c, c, 1)
        self.proj_out = nn.Conv3d(c, c, 1)

    def forward(self, x):
        B, C, T, H, W = x.shape
        h = self.norm(x)
        q = self.q(h).flatten(2).transpose(1, 2).unsqueeze(1)  # (B,1,L,C)
        k = self.k(h).flatten(2).transpose(1, 2).unsqueeze(1)
        v = self.v(h).flatten(2).transpose(1, 2).unsqueeze(1)
        h = F.scaled_dot_product_attention(q, k, v)
        h = h.squeeze(1).transpose(1, 2).view(B, C, T, H, W)
        return x + self.proj_out(h)


class _ResEmb3D(nn.Module):
    def __init__(self, c, emb_c, dropout=0, out_c=None):
        super().__init__()
        self.out_channels = out_c or c
        self.in_layers = nn.Sequential(_gn3d(c), nn.SiLU(), nn.Conv3d(c, self.out_channels, 3, padding=1))
        self.emb_layers = nn.Sequential(nn.SiLU(), nn.Linear(emb_c, 2 * self.out_channels))
        self.out_norm = _gn3d(self.out_channels)
        self.out_layers = nn.Sequential(nn.SiLU(), nn.Dropout(p=dropout),
                                        _zero_mod3d(nn.Conv3d(self.out_channels, self.out_channels, 3, padding=1)))
        self.skip = nn.Conv3d(c, self.out_channels, 1) if self.out_channels != c else nn.Identity()

    def forward(self, x, emb):
        h = self.in_layers(x)
        emb_out = self.emb_layers(emb).type(h.dtype)
        while len(emb_out.shape) < len(h.shape):
            emb_out = emb_out[..., None]
        scale, shift = torch.chunk(emb_out, 2, dim=1)
        h = self.out_norm(h) * (1 + scale) + shift
        h = self.out_layers(h)
        return self.skip(x) + h


class _TemporalConv3D(nn.Module):
    def __init__(self, c, k=5):
        super().__init__()
        p = k // 2
        self.norm = _gn3d(c)
        self.dwconv = nn.Conv3d(c, c, kernel_size=(k, 1, 1), padding=(p, 0, 0), groups=c)
        self.pwconv = nn.Conv3d(c, c, kernel_size=1)
        nn.init.zeros_(self.pwconv.weight)
        nn.init.zeros_(self.pwconv.bias)

    def forward(self, x):
        return x + self.pwconv(F.silu(self.dwconv(self.norm(x))))


class _LatentResizer3D(nn.Module):
    """Pure-3D latent resizer (arch identical to the reference upscaler)."""

    def __init__(self, in_channels=24, in_blocks=12, out_blocks=12, channels=512,
                 dropout=0.1, attn=False, temporal_every=2, temporal_kernel=5):
        super().__init__()
        self.conv_in = nn.Conv3d(in_channels, channels, 3, padding=1)
        embed_dim = 64
        self.embed = nn.Sequential(nn.Linear(1, embed_dim), nn.SiLU(), nn.Linear(embed_dim, embed_dim))
        self.in_blocks = nn.ModuleList()
        for b in range(in_blocks):
            if (b == 1 or b == in_blocks - 1) and attn:
                self.in_blocks.append(_Attn3D(channels))
            self.in_blocks.append(_ResEmb3D(channels, embed_dim, dropout))
            if temporal_every > 0 and b % temporal_every == 0:
                self.in_blocks.append(_TemporalConv3D(channels, temporal_kernel))
        self.out_blocks = nn.ModuleList()
        for b in range(out_blocks):
            if (b == 1 or b == out_blocks - 1) and attn:
                self.out_blocks.append(_Attn3D(channels))
            self.out_blocks.append(_ResEmb3D(channels, embed_dim, dropout))
            if temporal_every > 0 and b % temporal_every == 0:
                self.out_blocks.append(_TemporalConv3D(channels, temporal_kernel))
        self.norm_out = _gn3d(channels)
        self.conv_out = nn.Conv3d(channels, in_channels, 3, padding=1)

    def forward(self, x, scale=None, target_size=None):
        # v1.1: follow the weight dtype; callers may feed bf16/fp16 latents
        # while the checkpoint was loaded in fp32.
        x = x.to(self.conv_in.weight.dtype)
        if target_size is not None:
            size = target_size
        elif scale is not None:
            size = tuple(int(round(s * scale)) for s in x.shape[-3:])
        else:
            return x
        if size == x.shape[-3:]:
            return x
        emb = self.embed(torch.tensor([scale - 1 if scale is not None else 0.0],
                                      dtype=x.dtype, device=x.device).unsqueeze(0))
        x = self.conv_in(x)
        for b in self.in_blocks:
            if isinstance(b, _ResEmb3D):
                x = b(x, emb.expand(x.shape[0], -1))
            else:
                x = b(x)
        x = F.interpolate(x, size=size, mode="trilinear", align_corners=False)
        for b in self.out_blocks:
            if isinstance(b, _ResEmb3D):
                x = b(x, emb.expand(x.shape[0], -1))
            else:
                x = b(x)
        x = self.norm_out(x)
        x = F.silu(x)
        return self.conv_out(x)


_LATENT_MODEL_CACHE = {}
_H3_DISPATCH = None


def _h3_upscaler_dispatch():
    """找到共享的 checkpoint 架构分派模块 (找不到返回 None)。"""
    global _H3_DISPATCH
    if _H3_DISPATCH is not None:
        return _H3_DISPATCH
    try:
        import importlib.util as _ilu
        bases = []
        try:
            bases.extend(str(p) for p in folder_paths.get_folder_paths("custom_nodes"))
        except Exception:
            pass
        try:
            bases.append(os.path.join(folder_paths.base_path, "custom_nodes"))
        except Exception:
            pass
        for base in bases:
            p = os.path.join(base, "Comfyui_Minimax_h3_latent_Upscaler", "nodes",
                             "h3_upscaler_dispatch.py")
            if os.path.isfile(p):
                spec = _ilu.spec_from_file_location("h3_upscaler_dispatch_up4k", p)
                mod = _ilu.module_from_spec(spec)
                spec.loader.exec_module(mod)
                _H3_DISPATCH = mod
                break
    except Exception:
        _H3_DISPATCH = None
    return _H3_DISPATCH


def _filter_supported_latent_models(names, dirs):
    """剔除本节点加载不了的权重 (架构不匹配); 失败时原样返回。"""
    module = _h3_upscaler_dispatch()
    if module is None:
        return names
    try:
        kept = []
        for name in names:
            path = next((os.path.join(d, name) for d in dirs
                         if os.path.isfile(os.path.join(d, name))), None)
            if path is None:
                continue
            arch, _detail = module.classify_checkpoint(path)
            if arch in module.SUPPORTED_ARCHS:
                kept.append(name)
        return kept or names
    except Exception:
        return names


def _scan_latent_models():
    try:
        dirs = folder_paths.get_folder_paths(_LATENT_UPSCALE_FOLDER)
    except Exception:
        dirs = [os.path.join(folder_paths.models_dir, _LATENT_UPSCALE_FOLDER)]
    out = []
    for d in dirs:
        for ext in ("*.safetensors", "*.pth"):
            out.extend(glob.glob(os.path.join(d, ext)))
    names = sorted(os.path.basename(f) for f in out)
    # Steppe 生成式权重同目录存放（由主节点的 Steppe 引擎 / Steppe 潜空间节点使用），
    # 不是 3D 卷积潜空间放大器，这里排除，避免出现在 latent 节点的模型下拉里。
    names = [n for n in names if not n.lower().startswith("steppe")]
    # v1.1: 只列加载器真正支持的权重 —— models/latent_upscale_models/ 同时
    # 放着 pure-3D 卷积、clean 因子化注意力和 LTX-2.5 三种互不兼容的架构。
    return _filter_supported_latent_models(names, dirs)


def _pick_default_latent_model(models):
    for pref in ("minimax_h3_latent_upscaler_3d", "minimax_h3", "minimax"):
        for m in models:
            if pref in m:
                return m
    return models[0]


def _load_latent_3d_model(name, device, precision):
    key = f"{name}::{device}::{precision}"
    if key in _LATENT_MODEL_CACHE:
        return _LATENT_MODEL_CACHE[key]
    try:
        dirs = folder_paths.get_folder_paths(_LATENT_UPSCALE_FOLDER)
    except Exception:
        dirs = [os.path.join(folder_paths.models_dir, _LATENT_UPSCALE_FOLDER)]
    path = next((os.path.join(d, name) for d in dirs if os.path.exists(os.path.join(d, name))), None)
    if path is None:
        raise FileNotFoundError(f"latent upscaler model not found: {name} in {dirs}")
    # v1.1: 先辨认架构再决定用哪个实现 —— 该目录混着 pure-3D 卷积、clean
    # 因子化注意力和 LTX-2.5 三种互不兼容的权重, 选错会在 load_state_dict
    # 里炸出几百行 missing key。
    module = _h3_upscaler_dispatch()
    if module is not None:
        arch, detail = module.classify_checkpoint(path)
        if arch == module.ARCH_CLEAN_V3:
            model = module.load_clean_model(path, device, precision)
            _LATENT_MODEL_CACHE[key] = model
            print(f"[BSAI-H3] loaded clean latent upscaler: {name} (FP32, native 2x)")
            return model
        if arch != module.ARCH_PLAIN_3D:
            raise ValueError(
                f"'{name}' is not an H3 3D latent upscaler checkpoint ({detail}); "
                f"models/{_LATENT_UPSCALE_FOLDER}/ must only hold H3 upscaler weights.")
    if path.endswith(".safetensors"):
        from safetensors.torch import load_file
        sd = load_file(path, device="cpu")
    else:
        sd = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(sd, dict) and "model" in sd:
        sd = sd["model"]
    sd = {k: (v.to(torch.float16) if v.dtype == torch.float8_e4m3fn else v) for k, v in sd.items()}
    if any(k.startswith("upscaler.") for k in sd):
        sd = {k[len("upscaler."):]: v for k, v in sd.items() if k.startswith("upscaler.")}
    cfg = {"in_channels": 24, "in_blocks": 12, "out_blocks": 12, "channels": 512,
           "dropout": 0.1, "attn": False, "temporal_every": 2, "temporal_kernel": 5}
    if "conv_in.weight" in sd:
        cfg["in_channels"] = sd["conv_in.weight"].shape[1]
        cfg["channels"] = sd["conv_in.weight"].shape[0]
    in_ids, out_ids, t_in, t_out = set(), set(), set(), set()
    for k in sd.keys():
        m = re.match(r"in_blocks\.(\d+)\.in_layers\.", k)
        if m:
            in_ids.add(int(m.group(1)))
        m = re.match(r"out_blocks\.(\d+)\.in_layers\.", k)
        if m:
            out_ids.add(int(m.group(1)))
        m = re.match(r"in_blocks\.(\d+)\.dwconv\.weight", k)
        if m:
            t_in.add(int(m.group(1)))
        m = re.match(r"out_blocks\.(\d+)\.dwconv\.weight", k)
        if m:
            t_out.add(int(m.group(1)))
    if in_ids:
        cfg["in_blocks"] = len(in_ids)
    if out_ids:
        cfg["out_blocks"] = len(out_ids)
    if t_in or t_out:
        cfg["temporal_every"] = 2
        for k in sd:
            if k.endswith("dwconv.weight"):
                cfg["temporal_kernel"] = sd[k].shape[2]
                break
    else:
        cfg["temporal_every"] = 0
    model = _LatentResizer3D(**cfg)
    model.load_state_dict(sd, strict=True)
    model = model.to(device).eval().requires_grad_(False)
    dt = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}.get(precision, torch.float16)
    if dt != torch.float32:
        model = model.to(dt)
    _LATENT_MODEL_CACHE[key] = model
    print(f"[BSAI-H3] loaded learned latent upscaler: {name} "
          f"({cfg['in_blocks']}in/{cfg['out_blocks']}out, ch={cfg['channels']}, "
          f"temporal={'on' if cfg['temporal_every'] else 'off'}) {precision}")
    return model


# ---------------------------------------------------------------------------
# Latent node: H3 latent -> enlarged latent (32px aligned, second-pass refine)
#   - learned-3d (default): trained 3D-conv latent upscaler (borrowed method)
#   - nearest-exact / bilinear / area / bicubic / bislerp: classic interpolation
# ---------------------------------------------------------------------------
class BSAI_H3_Upscale4K_Latent:
    """H3 latent-space upscale aligned to the 32-px grid for safe second-pass sampling."""

    upscale_methods = ["learned-3d", "nearest-exact", "bilinear", "area", "bicubic", "bislerp"]

    @classmethod
    def INPUT_TYPES(cls):
        models = _scan_latent_models()
        if models:
            model_opts = models
            model_def = _pick_default_latent_model(models)
        else:
            model_opts = ["(no models found - place them in models/latent_upscale_models/)"]
            model_def = model_opts[0]
        return {
            "required": {
                "samples": ("LATENT",),
                "upscale_method": (cls.upscale_methods, {"default": "learned-3d"}),
                "scale_by": ("FLOAT", {"default": 1.5, "min": 1.0, "max": 8.0, "step": 0.01}),
                "model_name": (model_opts, {"default": model_def}),
                "precision": (["fp32", "fp16", "bf16"], {"default": "fp16"}),
            },
        }

    RETURN_TYPES = ("LATENT", "INT", "INT", "FLOAT", "STRING")
    RETURN_NAMES = ("LATENT", "width", "height", "effective_scale", "info")
    FUNCTION = "upscale"
    CATEGORY = "BSAI/H3"
    DESCRIPTION = (
        "H3-specific latent upscale with automatic 32-px alignment, for H3 second-pass sampling\n"
        "refinement (preserves subject consistency).\n"
        "learned-3d = trained 3D-conv latent SR network (method borrowed from Minimax_h3_latent_Upscaler,\n"
        "place minimax_h3_latent_upscaler_3d_fp16.safetensors in models/latent_upscale_models/);\n"
        "other methods = classic interpolation fallback.\n"
        "H3-specific latent upscale with 32-px alignment: learned-3d = trained 3D-conv\n"
        "latent SR network (method borrowed, weight in models/latent_upscale_models/),\n"
        "other methods = classic interpolation fallback."
    )

    LATENT_ALIGNMENT = 2
    H3_VAE_SPATIAL_DOWNSCALE = 16

    @staticmethod
    def _floor_aligned(value):
        return max(2, math.floor(value / 2) * 2)

    def _calculate_aligned_size(self, lw, lh, scale_by):
        if lw <= 0 or lh <= 0:
            raise ValueError("latent width/height must be > 0")
        long_is_width = lw >= lh
        long_in, short_in = (lw, lh) if long_is_width else (lh, lw)
        short_out = self._floor_aligned(short_in * scale_by)
        short_eff = short_out / short_in
        ideal_long = long_in * short_eff
        long_cap = self._floor_aligned(long_in * scale_by)
        lower = self._floor_aligned(ideal_long)
        candidates = {c for c in (lower, lower + 2, long_cap) if 2 <= c <= long_cap}
        long_out = min(candidates, key=lambda c: (abs(c - ideal_long), c))
        return (long_out, short_out) if long_is_width else (short_out, long_out)

    def _upscale_learned(self, samples, source, lw, lh, scale_by, model_name, precision):
        if scale_by < 1.0:
            raise ValueError("learned-3d only supports upscaling (scale_by >= 1.0)")
        if scale_by > 4.0:
            raise ValueError("learned-3d network only supports 1.0-4.0x upscale; lower scale_by")
        if not torch.cuda.is_available():
            raise RuntimeError("learned-3d requires a CUDA GPU")
        models = _scan_latent_models()
        if not models:
            raise FileNotFoundError(
                "learned latent model not found. Please place minimax_h3_latent_upscaler_3d_fp16.safetensors "
                "into ComfyUI/models/latent_upscale_models/")
        name = model_name if (model_name in models) else _pick_default_latent_model(models)
        dt = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[precision]
        dev = torch.device("cuda")
        model = _load_latent_3d_model(name, dev, precision)
        s = source.to(device=dev, dtype=dt, copy=True)
        was_4d = s.dim() == 4
        if was_4d:
            s = s.unsqueeze(2)
        b, c, t, h_in, w_in = s.shape
        ds = self.H3_VAE_SPATIAL_DOWNSCALE  # 16
        # pixel-space target (scale by multiplier)
        w_px = w_in * ds * scale_by
        h_px = h_in * ds * scale_by
        # align to 32-px pixel grid, width drives, keep proportion
        align = 32
        w_px_a = round(w_px / align) * align
        h_px_a = w_px_a / (w_in / h_in)
        # snap to VAE grid so latent sizes are exact integers
        w_px_f = round(w_px_a / ds) * ds
        h_px_f = round(h_px_a / ds) * ds
        w_out = max(1, int(w_px_f // ds))
        h_out = max(1, int(h_px_f // ds))
        if w_out == w_in and h_out == h_in:
            return (samples, w_in * ds, h_in * ds, 1.0,
                    f"learned-3d: no-op (same size) | model={name} | {precision}")
        norm_mean, norm_std = _latent_norm_tensors(dev, dt)
        with torch.inference_mode():
            s.sub_(norm_mean).div_(norm_std)
            out = model(s, scale=scale_by, target_size=(t, h_out, w_out))
            del s
            out.mul_(norm_std).add_(norm_mean)
        if was_4d:
            out = out.squeeze(2)
        out = out.to(device="cpu", dtype=source.dtype)
        torch.cuda.empty_cache()
        result = samples.copy()
        result["samples"] = out
        eff_actual = w_out / w_in
        info = (f"latent {lw}x{lh} -> {w_out}x{h_out} | pixel {w_in * ds}x{h_in * ds} -> "
                f"{w_out * ds}x{h_out * ds} | eff_scale {eff_actual:.4f}x | "
                f"learned-3d: {name} | {precision}")
        return (result, w_out * ds, h_out * ds, float(eff_actual), info)
    @_cudnn_fast
    def upscale(self, **kw):
        g = kw.get
        samples = g("samples")
        upscale_method = g("upscale_method", 'learned-3d')
        scale_by = g("scale_by", 1.5)
        model_name = g("model_name")
        precision = g("precision", 'fp16')
        import comfy.utils
        source = samples["samples"]
        lw, lh = source.shape[-1], source.shape[-2]
        if upscale_method == "learned-3d":
            return self._upscale_learned(samples, source, lw, lh, scale_by, model_name, precision)
        ow, oh = self._calculate_aligned_size(lw, lh, scale_by)
        result = samples.copy()
        result["samples"] = comfy.utils.common_upscale(source, ow, oh, upscale_method, "disabled")
        px_w, px_h = lw * self.H3_VAE_SPATIAL_DOWNSCALE, lh * self.H3_VAE_SPATIAL_DOWNSCALE
        po_w, po_h = ow * self.H3_VAE_SPATIAL_DOWNSCALE, oh * self.H3_VAE_SPATIAL_DOWNSCALE
        eff = ow / lw
        info = (
            f"latent {lw}x{lh} -> {ow}x{oh} | pixel {px_w}x{px_h} -> {po_w}x{po_h} | "
            f"eff_scale {eff:.4f}x | 32px aligned: True | method: {upscale_method}"
        )
        return (result, po_w, po_h, float(eff), info)


# ---------------------------------------------------------------------------
# Standalone face-restore node: works on any video / image frames, no upscale.
# Fixes H3 small / distant broken faces anywhere in a workflow.
# ---------------------------------------------------------------------------
class BSAI_H3_FaceRestore:
    """Detect faces (YOLOv8-Face) and regenerate facial structure with
    GFPGAN / CodeFormer (ONNX + GPU). Works standalone on any IMAGE frames."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                # Legacy Chinese labels accepted via VALIDATE_INPUTS and mapped by _LEGACY_FACE_RESTORE.
                "face_restore": (["Off", "GFPGANv1.4", "CodeFormer", "Small-Face (CodeFormer)"],
                                 {"default": "CodeFormer"}),
                # Legacy Chinese labels accepted via VALIDATE_INPUTS and mapped by _LEGACY_DET_BACKEND.
                "face_det_backend": (["Auto", "NPU Offload", "GPU1 (YOLOv8)"],
                                     {"default": "Auto"}),
                "face_det_conf": ("FLOAT", {"default": 0.15, "min": 0.05, "max": 0.95, "step": 0.05}),
                "face_blend": ("FLOAT", {"default": 0.70, "min": 0.1, "max": 1.0, "step": 0.05}),
                "face_fidelity": ("FLOAT", {"default": 0.60, "min": 0.0, "max": 1.0, "step": 0.05}),
                "face_temporal": ("FLOAT", {"default": 0.50, "min": 0.0, "max": 1.0, "step": 0.05}),
            },
        }

    @classmethod
    def VALIDATE_INPUTS(cls, input_types):
        return _validate_bsai_legacy(input_types)

    RETURN_TYPES = ("IMAGE", "INT", "STRING")
    RETURN_NAMES = ("IMAGE", "faces_detected", "info")
    FUNCTION = "restore"
    CATEGORY = "BSAI/H3"
    DESCRIPTION = (
        "Standalone face restoration for any frames: multi-backend face detection "
        "with GFPGAN/CodeFormer regeneration of facial features,\n"
        "NPU offload (Intel AI Boost) reduces GPU1 load,\n"
        "fixes small/distant broken faces and lost features in H3 wide shots; usable in any workflow.\n"
        "v2.2.0: inverted adaptive strength (small = stronger rebuild) + 2x pre-upscale + 1920 re-scan +\n"
        "auto-lowered fidelity for small faces + new \"Small-Face (CodeFormer)\" preset.\n"
        "Standalone face restoration for any frames: YOLOv8-Face multi-scale detect +\n"
        "GFPGAN/CodeFormer regenerate, fixes small/distant broken faces.\n"
        "v2.2.0: inverted adaptive strength (small=stronger) + 2x pre-upscale + 1920 re-scan."
    )
    @_cudnn_fast
    def restore(self, **kw):
        g = kw.get
        images = g("images")
        face_restore = g("face_restore", 'Off')
        face_restore = _LEGACY_FACE_RESTORE.get(face_restore, face_restore)
        face_det_backend_raw = g("face_det_backend", 'Auto')
        face_det_backend_raw = _LEGACY_DET_BACKEND.get(face_det_backend_raw, face_det_backend_raw)
        face_det_conf = g("face_det_conf", 0.15)
        face_blend = g("face_blend", 0.70)
        face_fidelity = g("face_fidelity", 0.60)
        face_temporal = g("face_temporal", 0.50)
        t0 = time.time()
        fr_mode = face_restore
        fr_conf = face_det_conf
        fr_blend = face_blend
        fr_fid = face_fidelity
        if face_restore == "Small-Face (CodeFormer)":
            fr_mode = "CodeFormer"
            fr_conf = min(0.12, float(face_det_conf))
            fr_blend = max(0.80, float(face_blend))
            fr_fid = min(0.40, float(face_fidelity))
        out, nf = _face_restore_frames(images, fr_mode, fr_conf, fr_blend, fr_fid,
                                     temporal=float(face_temporal),
                                     det_backend=_map_det_backend(face_det_backend_raw))
        info = (
            f"face restore: {face_restore} (conf={face_det_conf}, blend={face_blend}, fid={face_fidelity}, temporal={face_temporal}) | "
            f"faces detected: {nf} | frames: {images.shape[0]} | "
            f"time: {time.time() - t0:.2f}s | "
            f"device: {'cuda' if torch.cuda.is_available() else 'cpu'}"
        )
        return (out, nf, info)


# ===========================================================================
# Topaz Starlight engine backend ("完美档" 底座)
# ---------------------------------------------------------------------------
# 底座 = Topaz 星光 2.6 神经引擎（用户本机 ComfyUI/topaz_engine，生成式扩散
# 重绘放大，效果对标官方）。本插件在其基础上继续叠加优化：
#   - 人脸修复（YOLO + GFPGAN/CodeFormer 保真模式，v1.7.0 自适应强度）
#   - 细节增强 / softness（可选）
# 引擎为商业版权：仅在本机调用用户已有引擎，不随插件分发任何引擎/权重文件。
# ===========================================================================
import subprocess
import tempfile
import uuid


def _topaz_engine_dir():
    """Topaz 引擎目录：默认 <ComfyUI>/models/Topaz_Engine，兼容旧 <ComfyUI>/topaz_engine。"""
    here = os.path.dirname(os.path.abspath(__file__))
    comfy = os.path.dirname(os.path.dirname(here))
    for cand in (os.path.join(comfy, "models", "Topaz_Engine"),
                 os.path.join(comfy, "topaz_engine")):
        if os.path.exists(cand):
            return cand
    return os.path.join(comfy, "models", "Topaz_Engine")


def _topaz_ffmpeg():
    eng = _topaz_engine_dir()
    for sub in ("bin", "bin171"):
        p = os.path.join(eng, sub, "ffmpeg.exe")
        if os.path.exists(p):
            return p, os.path.join(eng, sub, "ffprobe.exe")
    raise RuntimeError("Topaz engine ffmpeg not found - place the engine pack in ComfyUI/models/Topaz_Engine (or legacy ComfyUI/topaz_engine)")


def _topaz_write_video(frames, fps, path, qp=14):
    """frames (B,H,W,3) uint8 RGB -> h264 nvenc mp4 (lossy intermediate)."""
    ffmpeg, _ = _topaz_ffmpeg()
    b, h, w, c = frames.shape
    cmd = [ffmpeg, '-y', '-loglevel', 'error',
           '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{w}x{h}', '-r', str(fps), '-i', '-',
           '-c:v', 'h264_nvenc', '-preset', 'p7', '-tune', 'hq',
           '-rc', 'constqp', '-qp', str(qp), '-pix_fmt', 'yuv420p', path]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    _, err = p.communicate(input=frames.tobytes())
    if p.returncode != 0:
        raise RuntimeError(f'ffmpeg encode failed: {err.decode(errors="replace")[:300]}')


def _topaz_read_video(path):
    """mp4 -> (B,H,W,3) uint8 RGB."""
    ffmpeg, ffprobe = _topaz_ffmpeg()
    pr = subprocess.run([ffprobe, '-v', 'error', '-select_streams', 'v:0',
                         '-show_entries', 'stream=width,height', '-of', 'csv=p=0', path],
                        capture_output=True, text=True)
    w, h = pr.stdout.strip().split(',')
    w, h = int(w), int(h)
    p = subprocess.run([ffmpeg, '-loglevel', 'error', '-i', path,
                        '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'], capture_output=True)
    if p.returncode != 0:
        raise RuntimeError(f'ffmpeg decode failed: {p.stderr.decode(errors="replace")[:200]}')
    raw = np.frombuffer(p.stdout, dtype=np.uint8)
    n = raw.size // (w * h * 3)
    return raw[: n * w * h * 3].reshape(n, h, w, 3)


def _topaz_run(in_path, out_path, scale, frames, w, h, strength, max_gpu_mem, model_id="slp-26",
               torch_compile="Off"):
    """Run Topaz neuroserver (Starlight / Astra) on a video file.

    v2.2.1: retry on neuroserver crash (exit 3221225478 = STATUS_IN_PAGE_ERROR,
    common on consecutive Astra runs when GPU memory isn't fully released).
    Retry strategy: up to 2 retries, each with 5s cooldown + torch CUDA cache
    clear + progressively lower max_gpu_mem (14 -> 12 -> 10) to reduce OOM/crash.
    """
    ASTRA_MODELS = ('astra', 'astrahq', 'astrasharp', 'astrafast')
    if model_id in ASTRA_MODELS and frames < 9:
        raise RuntimeError(
            f'Astra-series models require at least 9 input frames (got {frames}); '
            'the short-video paths of both engine builds are buggy. Use a longer clip.')
    eng = _topaz_engine_dir()
    ns = os.path.join(eng, "neuroserver171", "neuroserver.exe")
    if not os.path.exists(ns):
        raise RuntimeError(f"neuroserver.exe not found: {ns} - place the Topaz engine pack in ComfyUI/models/Topaz_Engine")
    model_store = os.path.join(eng, "models")
    tvmd = os.path.join(eng, "tvmd")
    lic = os.path.join(tvmd, "VR.lic") if os.path.exists(os.path.join(tvmd, "VR.lic")) \
        else os.path.join(model_store, "VR.lic")
    env = os.environ.copy()
    ffmpeg, _ = _topaz_ffmpeg()
    env['PATH'] = os.path.dirname(ffmpeg) + os.pathsep + env.get('PATH', '')
    env['TOPAZ_MODEL_STORE'] = model_store
    env['TVAI_MODEL_DIR'] = tvmd
    env['TOPAZLABS_LICENSE'] = lic
    # 星光带 softness=1（官方默认），Astra 家族不带
    if model_id == 'slp-26':
        filters = '[{"model": "%s", "enhancement_strength": %s, "softness": 1' % (model_id, strength)
    else:
        filters = '[{"model": "%s", "enhancement_strength": %s' % (model_id, strength)
    # 引擎内置 torch.compile 透传（正确键: torch_compile + torch_compile_args_dit/vae，
    # 由 pyd schema 实证；slp-26 实测无加速，默认 Off）
    if torch_compile in ("inductor", "cudagraphs"):
        cfg = '{"backend": "%s", "mode": "default", "fullgraph": false, "dynamic": false}' % torch_compile
        filters += (', "torch_compile": %s, "torch_compile_args_dit": %s, "torch_compile_args_vae": %s'
                    % (cfg, cfg, cfg))
    filters += '}]'
    if torch_compile in ("inductor", "cudagraphs"):
        print(f"[BSAI-H3/Topaz] torch_compile={torch_compile} passed through (first run includes compile cost, kicks in after warmup)")
    ow = int(round(w * scale)); ow += ow % 2
    oh = int(round(h * scale)); oh += oh % 2
    NS_ENC = ('-c:v h264_nvenc -profile:v high -pix_fmt yuv420p -g 30 -preset p4 -tune hq '
              '-rc constqp -qp 23 -rc-lookahead 10 -spatial_aq 0 -b:v 0 -bf 0')

    max_attempts = 3
    last_err = None
    for attempt in range(max_attempts):
        # progressively lower GPU memory on retries to reduce crash probability
        gpu_mem = max_gpu_mem if attempt == 0 else max(8.0, max_gpu_mem - 2.0 * attempt)
        cmd = [ns, '--once', '--input-path', in_path, '--output-path', out_path,
               '--start-frame-idx', '0', '--end-frame-idx', str(frames),
               '--max-gpu-mem', str(gpu_mem), '--filters', filters,
               '--output-width', str(ow), '--output-height', str(oh),
               '--upscale-factor', str(scale), '--ffmpeg-encoding', NS_ENC]
        if attempt == 0:
            print(f"[BSAI-H3/Topaz] Starlight engine: {ns} | model: {model_id} | {frames} frames {w}x{h} -> {ow}x{oh} (x{scale})")
        else:
            print(f"[BSAI-H3/Topaz] retry {attempt}/{max_attempts-1} | max_gpu_mem={gpu_mem} | model: {model_id}")
        # clear torch CUDA cache before each neuroserver launch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
        try:
            proc = subprocess.Popen(cmd, env=env, cwd=os.path.dirname(ns),
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                    encoding='utf-8', errors='replace')
            for line in proc.stdout:
                line = line.rstrip()
                if line:
                    print("  [Topaz] " + line)
            proc.wait()
            if proc.returncode != 0:
                last_err = RuntimeError(f'neuroserver failed (exit {proc.returncode})')
                if attempt < max_attempts - 1:
                    print(f"[BSAI-H3/Topaz] neuroserver crashed (exit {proc.returncode}), retrying in 5s...")
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    time.sleep(5)
                    continue
                else:
                    raise last_err
            if not os.path.isfile(out_path):
                last_err = RuntimeError('neuroserver produced no output file')
                if attempt < max_attempts - 1:
                    time.sleep(3)
                    continue
                else:
                    raise last_err
            # success
            if attempt > 0:
                print(f"[BSAI-H3/Topaz] retry succeeded (attempt {attempt})")
            return
        except RuntimeError:
            raise
        except Exception as e:
            last_err = e
            if attempt < max_attempts - 1:
                print(f"[BSAI-H3/Topaz] error: {e}, retrying...")
                time.sleep(5)
                continue
            else:
                raise
    raise last_err or RuntimeError('neuroserver failed after all retries')


# ---------------------------------------------------------------------------
# Wonder 3.5 (图像模型) —— Topaz Photo 自带神经引擎 (neuroserver/, v20260728)
# ---------------------------------------------------------------------------
# 验证结论 (2026-09-16):
#   * neuroserver171 (v20260809, 星光/Astra 用) 的 wonder3-win 只在内部注册表存在,
#     CLI 无别名, 穷举全部候选 ID 均 "Model X not found", 无法调用。
#   * Topaz Photo 自带的 neuroserver (v20260728) 注册了 "Wonder 3.5" (应用层 ID),
#     权重包 wonder-all (48 blob, ~7.02GB) 在本机
#     <Topaz_Engine>/Topaz Labs LLC/Topaz Photo/models/neuroserver/wonder-all。
#   * 该引擎中 Wonder 3.5 是"图像模型"：只接受单张图片输入（官方 ComfyUI 集成
#     TopazImageEnhanceV2 同样只支持单张图片），视频/帧序列输入会失败。因此
#     本插件对视频按"逐帧独立处理"接入，失去引擎内时域一致性（模型本身即如此设计）。


def _topaz_engine_wonder():
    """解析 Wonder 3.5 专用运行环境: (neuroserver.exe 绝对路径, 应用模型库路径)。

    返回:
        ns:    Topaz Photo 自带 neuroserver\neuroserver.exe (v20260728)
        store: 含 wonder-all 权重包的应用模型库目录
    """
    eng = _topaz_engine_dir()
    ns = os.path.join(eng, "neuroserver", "neuroserver.exe")
    if not os.path.exists(ns):
        raise RuntimeError(
            f"Wonder 3.5 requires the Topaz Photo built-in engine: {ns} not found.\n"
            f"Place the whole neuroserver engine pack from your Topaz Photo install under "
            f"ComfyUI/models/Topaz_Engine/neuroserver (including Lib/dml/DLLs).")
    store_candidates = (
        os.path.join(eng, "Topaz Labs LLC", "Topaz Photo", "models", "neuroserver"),
        os.path.join(eng, "Topaz Labs LLC", "Topaz Photo", "models"),
    )
    store = None
    for cand in store_candidates:
        if os.path.isdir(os.path.join(cand, "wonder-all")):
            store = cand
            break
    if store is None:
        raise RuntimeError(
            f"Wonder 3.5 weight pack wonder-all not found (searched {store_candidates}).\n"
            f"Make sure the weights are under <Topaz_Engine>/Topaz Labs LLC/Topaz Photo/models/neuroserver/wonder-all.")
    return ns, store


def _topaz_run_image(in_path, out_path, scale, w, h, strength, max_gpu_mem):
    """Wonder 3.5 单张图片模式: in_path(PNG) -> out_path(PNG)。

    与视频路径的区别: 用 Photo 引擎 (neuroserver/), 模型 ID 固定 "Wonder 3.5",
    不传 --ffmpeg-encoding（输出为 PNG，由扩展名决定容器）。
    """
    ns, store = _topaz_engine_wonder()
    env = os.environ.copy()
    ffmpeg, _ = _topaz_ffmpeg()
    env['PATH'] = os.path.dirname(ffmpeg) + os.pathsep + env.get('PATH', '')
    env['TOPAZ_MODEL_STORE'] = store
    # Photo 引擎自管授权；显式清除 Video 引擎的授权/模型目录变量避免串扰
    env.pop('TVAI_MODEL_DIR', None)
    env.pop('TOPAZLABS_LICENSE', None)
    env.pop('PYTHONHOME', None)
    env.pop('PYTHONPATH', None)
    filters = '[{"model": "Wonder 3.5", "enhancement_strength": %s}]' % strength
    ow = int(round(w * scale)); ow += ow % 2
    oh = int(round(h * scale)); oh += oh % 2

    max_attempts = 3
    last_err = None
    for attempt in range(max_attempts):
        gpu_mem = max_gpu_mem if attempt == 0 else max(8.0, max_gpu_mem - 2.0 * attempt)
        cmd = [ns, '--once', '--input-path', in_path, '--output-path', out_path,
               '--start-frame-idx', '0', '--end-frame-idx', '1',
               '--max-gpu-mem', str(gpu_mem), '--filters', filters,
               '--output-width', str(ow), '--output-height', str(oh),
               '--upscale-factor', str(scale)]
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
        try:
            proc = subprocess.Popen(cmd, env=env, cwd=os.path.dirname(ns),
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                    encoding='utf-8', errors='replace')
            for line in proc.stdout:
                line = line.rstrip()
                if line:
                    print("  [Topaz] " + line)
            proc.wait()
            if proc.returncode != 0:
                last_err = RuntimeError(f'neuroserver failed (exit {proc.returncode})')
                if attempt < max_attempts - 1:
                    print(f"[BSAI-H3/Topaz] neuroserver crashed (exit {proc.returncode}), retrying in 5s...")
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    time.sleep(5)
                    continue
                else:
                    raise last_err
            if not os.path.isfile(out_path):
                last_err = RuntimeError('neuroserver produced no output file')
                if attempt < max_attempts - 1:
                    time.sleep(3)
                    continue
                else:
                    raise last_err
            return
        except RuntimeError:
            raise
        except Exception as e:
            last_err = e
            if attempt < max_attempts - 1:
                print(f"[BSAI-H3/Topaz] error: {e}, retrying...")
                time.sleep(5)
                continue
            else:
                raise
    raise last_err or RuntimeError('neuroserver failed after all retries')


def _topaz_upscale_images(frames, scale, strength, max_gpu_mem):
    """Wonder 3.5 逐帧图像处理: (B,H,W,3) uint8 RGB -> (B,H',W',3) uint8。

    Wonder 3.5 在 Photo 引擎中是图像模型，只能逐帧单张处理；每帧独立调用引擎
    （模型权重首次推理时加载进显存）。多帧视频请预估耗时：约 1 分钟/帧(512x512
    放大2x 实测)。
    """
    b, h, w, c = frames.shape
    if c != 3:
        raise ValueError(f"Topaz Wonder requires RGB 3 channels, got {c}")
    if b < 1:
        raise ValueError("empty frame input")
    if b > 1:
        print(f"[BSAI-H3/Topaz] Wonder 3.5 is an image model; processing video frame by frame: {b} frames, "
              f"~{b} engine calls (model loads per frame, slower)...")
    tag = uuid.uuid4().hex[:10]
    work = os.path.join(tempfile.gettempdir(), f'topaz_wonder_{tag}')
    os.makedirs(work, exist_ok=True)
    ffmpeg, _ = _topaz_ffmpeg()
    ow = int(round(w * scale)); ow += ow % 2
    oh = int(round(h * scale)); oh += oh % 2
    try:
        outs = []
        for i in range(b):
            fin = os.path.join(work, f'f{i:06d}.png')
            fout = os.path.join(work, f'o{i:06d}.png')
            p = subprocess.run(
                [ffmpeg, '-y', '-loglevel', 'error',
                 '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{w}x{h}', '-i', '-',
                 '-frames:v', '1', '-pix_fmt', 'rgb24', fin],
                input=frames[i].tobytes(), stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            if p.returncode != 0:
                raise RuntimeError(f'ffmpeg single-frame write failed: {p.stderr.decode(errors="replace")[:300]}')
            t0 = time.time()
            print(f"[BSAI-H3/Topaz] Wonder 3.5 frame {i + 1}/{b} ({w}x{h} -> {ow}x{oh}, x{scale}) ...")
            _topaz_run_image(fin, fout, scale, w, h, strength, max_gpu_mem)
            pr = subprocess.run(
                [ffmpeg, '-loglevel', 'error', '-i', fout,
                 '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'],
                capture_output=True)
            if pr.returncode != 0:
                raise RuntimeError(f'ffmpeg read-back of output failed: {pr.stderr.decode(errors="replace")[:300]}')
            raw = np.frombuffer(pr.stdout, dtype=np.uint8)
            need = ow * oh * 3
            if raw.size != need:
                raise RuntimeError(
                    f'Wonder output size mismatch: expected {ow}x{oh}, got {raw.size // 3} pixels'
                    f'({raw.size // (oh * 3)}x{raw.size // (ow * 3)})')
            outs.append(raw.reshape(oh, ow, 3))
            print(f"[BSAI-H3/Topaz] frame {i + 1}/{b} done ({time.time() - t0:.1f}s)")
        return np.stack(outs)
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _topaz_upscale(frames, fps, scale, strength, max_gpu_mem, qp=14, model_id="slp-26",
                   torch_compile="Off"):
    """frames (B,H,W,3) uint8 RGB -> Topaz engine upscaled (B,H',W',3) uint8."""
    if model_id == 'wonder-3.5':
        return _topaz_upscale_images(frames, scale, strength, max_gpu_mem)
    tag = uuid.uuid4().hex[:10]
    tmp = tempfile.gettempdir()
    in_v = os.path.join(tmp, f'topaz_in_{tag}.mp4')
    out_v = os.path.join(tmp, f'topaz_out_{tag}.mp4')
    b, h, w, c = frames.shape
    try:
        _topaz_write_video(frames, fps, in_v, qp)
        _topaz_run(in_v, out_v, scale, b, w, h, strength, max_gpu_mem, model_id,
                   torch_compile)
        return _topaz_read_video(out_v)
    finally:
        for f in (in_v, out_v):
            try:
                if os.path.isfile(f):
                    os.remove(f)
            except OSError:
                pass


class BSAI_TopazEngine_FaceRestore:
    """Topaz Engine (Starlight/Astra neural engine) upscale + face restoration.

    Base = Topaz neural engine (default ComfyUI/models/Topaz_Engine, legacy
    topaz_engine also accepted). Models: Starlight 2.6 / Astra family.
    Stacks this plugin's face restoration (fidelity mode) + detail enhancement
    on top of the engine output.
    """

    # Legacy Chinese label accepted via VALIDATE_INPUTS and mapped by _LEGACY_TOPAZ_MODEL.
    TOPAZ_MODELS = ["Starlight 2.6", "Astra", "Astra HQ", "Astra Sharp", "Astra Fast", "Wonder 3.5"]
    TOPAZ_MODEL_IDS = {"Starlight 2.6": "slp-26", "Astra": "astra", "Astra HQ": "astrahq",
                       "Astra Sharp": "astrasharp", "Astra Fast": "astrafast",
                       "Wonder 3.5": "wonder-3.5"}

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "model": (cls.TOPAZ_MODELS, {"default": "Starlight 2.6",
                                    "tooltip": "Starlight 2.6 = default best; Astra family needs >=9 frames; Wonder 3.5 = image model, per-frame (slow)"}),
                "scale": ("FLOAT", {"default": 2.0, "min": 1.0, "max": 4.0, "step": 0.01,
                                              "tooltip": "Upscale factor 1-4 (fraction ok)"}),
                "enhancement_strength": ("FLOAT", {"default": 1.0, "min": 0.5, "max": 1.5, "step": 0.1,
                                                              "tooltip": "0.7 soft / 1.0 default / 1.3 most detail"}),
                "max_gpu_mem": ("FLOAT", {"default": 22.0, "min": 8.0, "max": 32.0, "step": 0.1,
                                                    "tooltip": "Max VRAM cap (GB); 22 is stable on 24GB cards (peak ~9.6GB), 14 was the old default"}),
                "torch_compile": (["Off", "inductor", "cudagraphs"], {"default": "Off",
                    "tooltip": "torch.compile switch (passes torch_compile + args_dit/vae); no speedup measured on slp-26, default Off"}),
                "fps": ("INT", {"default": 24, "min": 1, "max": 120}),
                "qp": ("INT", {"default": 14, "min": 0, "max": 40,
                                         "tooltip": "Input encode quality, lower = more lossless"}),
                # Legacy Chinese labels accepted via VALIDATE_INPUTS and mapped by _LEGACY_FACE_RESTORE.
                "face_restore": (["Off", "GFPGANv1.4", "CodeFormer", "Small-Face (CodeFormer)"],
                                 {"default": "Off"}),
                # Legacy Chinese labels accepted via VALIDATE_INPUTS and mapped by _LEGACY_DET_BACKEND.
                "face_det_backend": (["Auto", "NPU Offload", "GPU1 (YOLOv8)"],
                                     {"default": "Auto"}),
                "face_det_conf": ("FLOAT", {"default": 0.15, "min": 0.05, "max": 0.95, "step": 0.05}),
                "face_blend": ("FLOAT", {"default": 0.70, "min": 0.1, "max": 1.0, "step": 0.05}),
                "face_fidelity": ("FLOAT", {"default": 0.60, "min": 0.0, "max": 1.0, "step": 0.05}),
                "face_temporal": ("FLOAT", {"default": 0.50, "min": 0.0, "max": 1.0, "step": 0.05}),
                "detail_amount": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.5, "step": 0.05}),
                "detail_radius": ("FLOAT", {"default": 1.8, "min": 0.3, "max": 8.0, "step": 0.1}),
                "softness": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05}),
                "detail_mode": (["classic", "smart"], {"default": "smart"}),
            },
        }

    @classmethod
    def VALIDATE_INPUTS(cls, input_types):
        return _validate_bsai_legacy(input_types)

    RETURN_TYPES = ("IMAGE", "INT", "INT", "FLOAT", "STRING")
    RETURN_NAMES = ("IMAGE", "width", "height", "scale_used", "info")
    FUNCTION = "run"
    CATEGORY = "BSAI/H3"
    DESCRIPTION = (
        "BSAI Topaz Engine Face Restore: drives the local Topaz neural engine "
        "(Starlight 2.6 / Astra / Wonder 3.5, default ComfyUI/models/Topaz_Engine) for "
        "generative upscale, then stacks this plugin's fidelity-first face restore "
        "and detail enhancement on top. Wonder 3.5 is a Topaz Photo image model "
        "(neuroserver/ engine, weights under Topaz Labs LLC/Topaz Photo/models/neuroserver/wonder-all), "
        "so video is processed frame by frame. "
        "Topaz engine tier: generative upscale (Starlight/Astra/Wonder 3.5) +\n"
        "our fidelity-first face restore + optional detail/softness on top."
    )

    @_cudnn_fast
    def run(self, **kw):
        g = kw.get
        images = g("images")
        model = g("model", "Starlight 2.6")
        model = _LEGACY_TOPAZ_MODEL.get(model, model)
        scale = g("scale", 2.0)
        enhancement_strength = g("enhancement_strength", 1.0)
        max_gpu_mem = g("max_gpu_mem", 22.0)
        torch_compile = g("torch_compile", "Off")
        fps = g("fps", 24)
        qp = g("qp", 14)
        face_restore = g("face_restore", "Off")
        face_restore = _LEGACY_FACE_RESTORE.get(face_restore, face_restore)
        face_det_backend_raw = g("face_det_backend", 'Auto')
        face_det_backend_raw = _LEGACY_DET_BACKEND.get(face_det_backend_raw, face_det_backend_raw)
        face_det_conf = g("face_det_conf", 0.15)
        face_blend = g("face_blend", 0.70)
        face_fidelity = g("face_fidelity", 0.60)
        face_temporal = g("face_temporal", 0.50)
        detail_amount = g("detail_amount", 0.0)
        detail_radius = g("detail_radius", 1.5)
        softness = g("softness", 0.0)
        detail_mode = g("detail_mode", "classic")
        t0 = time.time()
        # ── RGBA / 通道序自适应：Topaz 引擎只收 RGB，4 通道自动 alpha 合成转 RGB ──
        if images.dim() == 4:
            b, h, w, c = images.shape
            if c not in (3, 4) and b in (3, 4):
                # channels-first [B,C,H,W] 罕见布局 → 转 BHWC
                images = images.permute(0, 2, 3, 1)
                b, h, w, c = images.shape
            if c == 4:
                rgb = images[..., :3].clamp(0, 1)
                alpha = images[..., 3:4].clamp(0, 1)
                if bool((alpha < 1.0).any()):
                    # 存在半透明像素 → 合成到纯黑背景，保留透明边缘信息
                    images = rgb * alpha + 0.0 * (1 - alpha)
                else:
                    images = rgb
                b, h, w, c = images.shape
        else:
            b, h, w, c = images.shape
        if c != 3:
            raise ValueError(f"Topaz tier requires RGB 3 channels, got {c}")
        model_id = self.TOPAZ_MODEL_IDS.get(model, "slp-26")
        frames = (images * 255.0).clamp(0, 255).cpu().numpy().astype(np.uint8)
        out = _topaz_upscale(frames, fps, scale, enhancement_strength, max_gpu_mem, qp, model_id,
                            torch_compile)
        out_t = torch.from_numpy(out.astype(np.float32) / 255.0)
        nf = 0
        if face_restore != "Off":
            fr_mode = face_restore
            fr_conf = face_det_conf
            fr_blend = face_blend
            fr_fid = face_fidelity
            if face_restore == "Small-Face (CodeFormer)":
                fr_mode = "CodeFormer"
                fr_conf = min(0.12, float(face_det_conf))
                fr_blend = max(0.80, float(face_blend))
                fr_fid = min(0.40, float(face_fidelity))
            out_t, nf = _face_restore_frames(out_t, fr_mode, fr_conf, fr_blend, fr_fid,
                                            temporal=float(face_temporal),
                                            det_backend=_map_det_backend(face_det_backend_raw))
        if (detail_amount > 0 or softness > 0) and torch.cuda.is_available():
            dev = torch.cuda.current_device()
            x = out_t.to(dev).permute(0, 3, 1, 2)
            if detail_amount > 0:
                x = _detail_enhance_gpu(x, detail_amount, detail_radius, detail_mode)
            if softness > 0:
                x = _soften_gpu(x, softness)
            out_t = x.permute(0, 2, 3, 1).cpu()
        bh, bw = out_t.shape[1], out_t.shape[2]
        used = float(out_t.shape[2]) / float(w)
        elapsed = time.time() - t0
        info = (
            f"Topaz Engine [{model_id}]: {scale}x (strength={enhancement_strength}) | "
            f"output: {bw}x{bh} | scale_used: {used:.3f}x | "
            f"face: {face_restore} (blend={face_blend}, fid={face_fidelity}, faces={nf}) | "
            f"detail: {detail_amount}@{detail_radius} ({detail_mode}) | softness: {softness} | "
            f"torch_compile: {torch_compile} | frames: {b} | time: {elapsed:.1f}s | device: cuda"
        )
        return (out_t, bw, bh, used, info)


# ---------------------------------------------------------------------------
# Standalone DLSS 5 node: any video / image frames through DLSS SR + NR.
# ---------------------------------------------------------------------------
class BSAI_H3_DLSS5:
    """DLSS 5 (NVIDIA Super Resolution + Neural Rendering) 视频超分独立节点。

    通过 video2dlssnr.exe 以原始 RGBA 管道驱动 DLSS 超分 + 神经渲染（NGX
    feature 18），任意视频/图片帧可直接放大，带光流运动矢量保证时序稳定。
    独立于 Real-ESRGAN / Topaz / FlashVSR 等引擎，RTX 显卡专用。
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "scale": ("FLOAT", {"default": 2.0, "min": 1.0, "max": 3.0, "step": 0.05,
                                               "tooltip": "DLSS SR upscale factor 1-3 (1 = native resolution, neural render only)"}),
                "style": (["Cinematic", "Default", "Natural"], {"default": "Cinematic",
                                                                        "tooltip": "Cinematic cleanest / Natural keeps skin tone / Default"}),
                "preset": (["Default", "Preset 1", "Preset 2", "Preset 3"], {"default": "Default"}),
                "intensity": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05}),
                "local_structure": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05}),
                "local_tone": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05}),
                "skin": ("FLOAT", {"default": 0.0, "min": -1.0, "max": 2.0, "step": 0.05,
                                          "tooltip": "0 = keep original skin texture (recommended for video); >0 = stronger skin processing; <0 = model default"}),
                "global_tone": ("FLOAT", {"default": -1.0, "min": -1.0, "max": 2.0, "step": 0.05,
                                                     "tooltip": "<0 = model default"}),
                "detail": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05,
                                            "tooltip": "0 = pure SR without added detail, 1 = full neural render (1 or higher recommended for video)"}),
                "color": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05,
                                           "tooltip": "0 = keep original hue (for video, 1 makes skin greasy, 0 recommended); 1 = use NR color"}),
                "motion": ("BOOLEAN", {"default": True,
                                                       "tooltip": "Optical flow motion vectors -> temporal stability against flicker"}),
                "motion_engine": (["auto", "nvof", "lk"], {"default": "auto",
                                                                       "tooltip": "auto = NVOF hardware optical flow, otherwise LK compute shader"}),
                "adapter": ("INT", {"default": 0, "min": 0, "max": 15}),
            },
        }

    RETURN_TYPES = ("IMAGE", "INT", "INT", "FLOAT", "STRING")
    RETURN_NAMES = ("IMAGE", "width", "height", "scale_used", "info")
    FUNCTION = "run"
    CATEGORY = "BSAI/H3"
    DESCRIPTION = (
        "DLSS 5 standalone video upscaler: DLSS Super Resolution + Neural Rendering (NGX feature 18),\n"
        "driven by video2dlssnr.exe over a raw RGBA pipe, RTX hardware-accelerated.\n"
        "• Pure SR: detail=0 (only upscale, no neural rendering)\n"
        "• Best quality: detail=1 + Cinematic + motion (optical-flow temporal)\n"
        "Requires exe + nvngx_dlss.dll + nvngx_dlssnr.dll in place (see README).\n"
        "DLSS 5 standalone video upscaler: DLSS SR + Neural Rendering via video2dlssnr.exe."
    )

    @_cudnn_fast
    def run(self, **kw):
        g = kw.get
        images = g("images")
        scale = g("scale", 2.0)
        style = g("style", "Cinematic")
        preset = g("preset", "Default")
        intensity = g("intensity", 1.0)
        local_structure = g("local_structure", 1.0)
        local_tone = g("local_tone", 1.0)
        skin = g("skin", -1.0)
        global_tone = g("global_tone", -1.0)
        detail = g("detail", 1.0)
        color = g("color", 1.0)
        motion = g("motion", True)
        motion_engine = g("motion_engine", "auto")
        adapter = g("adapter", 0)
        t0 = time.time()
        try:
            model_management.unload_all_models()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()
        except Exception:
            pass
        out = _dlssnr_upscale(
            images, float(scale), style=style, preset=preset, intensity=float(intensity),
            local_structure=float(local_structure), local_tone=float(local_tone),
            skin=float(skin), global_tone=float(global_tone), detail=float(detail),
            color=float(color), motion=bool(motion), motion_engine=motion_engine,
            adapter=int(adapter),
        )
        bh, bw = out.shape[1], out.shape[2]
        eff = float(out.shape[2]) / float(images.shape[2])
        elapsed = time.time() - t0
        info = (
            f"DLSS 5: {bw}x{bh} (eff={eff:.3f}x) | style={style} preset={preset} "
            f"intensity={intensity} detail={detail} color={color} | motion={motion_engine} | "
            f"frames={images.shape[0]} | time={elapsed:.2f}s | "
            f"device: {'cuda' if torch.cuda.is_available() else 'cpu'}"
        )
        return (out, bw, bh, float(eff), info)


NODE_CLASS_MAPPINGS = {
    "BSAI_H3_Upscale4K": BSAI_H3_Upscale4K,
    "BSAI_H3_Upscale4K_Latent": BSAI_H3_Upscale4K_Latent,
    "BSAI_H3_FaceRestore": BSAI_H3_FaceRestore,
    "BSAI Topaz Engine Face Restore": BSAI_TopazEngine_FaceRestore,
    "BSAI_H3_DLSS5": BSAI_H3_DLSS5,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "BSAI_H3_Upscale4K": "BSAI H3 upscale 4K",
    "BSAI_H3_Upscale4K_Latent": "BSAI H3 upscale 4K Latent",
    "BSAI_H3_FaceRestore": "BSAI H3 Face Restore",
    "BSAI Topaz Engine Face Restore": "BSAI Topaz Engine Face Restore",
    "BSAI_H3_DLSS5": "BSAI H3 DLSS 5 Upscale",
}
