# -*- coding: utf-8 -*-
"""RelayVSR 分段解码等效性自检（不需要 GPU / 不需要模型权重）。

用一个仿真 Flash 解码器复刻 comfy.ldm.wan.model_vsr.RelayFlash.decode 的窗口语义：
  - 关键帧每 15 帧一个窗口，最后一个关键帧是末帧；
  - 每个窗口的 history 在窗口开头重新初始化（所以窗口之间本来就是独立的）；
  - 窗口 w 输出帧 keyframes[w]..keyframes[w+1]，其中 keyframes[w] 只有 window 0 才写；
  - 每帧的像素值由「该窗口的起止关键帧下标」决定 —— 于是段首那一帧如果被重算，
    值会和上一段按上一窗口算出来的不同，正好能验证接缝有没有被写坏。

然后对比：
  A) 原路径 vae.decode(整段) -> movedim -> reshape
  B) 新路径 _relayvsr_decode_flash(分段)
要求逐元素完全相等。

用法（在 ComfyUI 根目录下）：
  python ..\custom_nodes\BSAI-H3-upscale-4K\tools\self_test_relayvsr_decode_seg.py
或直接：
  C:\\BSAI\\ComfyUI-BSAI_pro_v43\\python\\python.exe tools\\self_test_relayvsr_decode_seg.py
"""
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PLUGIN = os.path.dirname(HERE)
COMFY = os.path.abspath(os.path.join(PLUGIN, "..", ".."))

if COMFY not in sys.path:
    sys.path.insert(0, COMFY)

import torch  # noqa: E402

# 不要碰 CUDA：验证只关心形状/数值，GPU 可能在跑别的任务
torch.cuda.is_available = lambda: False  # type: ignore[assignment]

import comfy.model_management as model_management  # noqa: E402

model_management.load_models_gpu = lambda *a, **k: None  # type: ignore[assignment]


def load_plugin():
    path = os.path.join(PLUGIN, "bsai_h3_upscale_4k.py")
    spec = importlib.util.spec_from_file_location("bsai_h3_upscale_4k_selftest", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


INTERVAL = 15


def keyframes_of(frames):
    return list(range(0, frames - 1, INTERVAL)) + [frames - 1]


class FakeFlash:
    """复刻 RelayFlash.decode 的窗口循环，像素值只依赖 (起关键帧, 止关键帧, 帧内序号)。"""

    def __init__(self, h_lat=4, w_lat=6, up=2, fail_over_frames=None):
        self.h_lat, self.w_lat, self.up = h_lat, w_lat, up
        self.fail_over_frames = fail_over_frames   # 模拟 OOM：单次调用超过 N 帧就报错

    def decode_output_shape(self, input_shape, lq_images=None, detail=1.0):
        assert lq_images is not None
        frames, h, w = lq_images.shape[:3]
        kf = keyframes_of(frames)
        assert tuple(input_shape[2:]) == (len(kf), self.h_lat, self.w_lat), \
            f"latent {tuple(input_shape[2:])} 与 {frames}f 的关键帧数 {len(kf)} 不匹配"
        return (input_shape[0], 3, frames, h * self.up, w * self.up)

    def decode(self, x, lq_images=None, output_buffer=None, detail=1.0):
        shape = self.decode_output_shape(x.shape, lq_images=lq_images)
        if self.fail_over_frames and shape[2] > self.fail_over_frames:
            raise RuntimeError("CUDA out of memory (simulated)")
        out = output_buffer
        if out is None:
            out = torch.empty(shape, dtype=torch.float32)
        frames = lq_images.shape[0]
        kf = keyframes_of(frames)
        # x[:, :, i] 恒等于「全局关键帧下标 i」，用来还原真实配对
        start = int(round(float(x[0, 0, 0, 0, 0])))
        for window, (first, last) in enumerate(zip(kf, kf[1:])):
            g_start = start
            g_end = int(round(float(x[0, 0, min(window + 1, len(kf) - 1), 0, 0])))
            for i, frame in enumerate(range(first, last + 1)):
                if window == 0 or frame > first:
                    out[:, :, frame] = g_start * 100 + g_end + i * 0.01
            start = g_end
        return out


class FakeVAE:
    def __init__(self, flash, dtype=torch.float32):
        self.first_stage_model = flash
        self.device = torch.device("cpu")
        self.vae_dtype = dtype
        self.output_device = torch.device("cpu")
        self.patcher = object()
        self.disable_offload = True
        self.calls = 0

    def vae_output_dtype(self):
        return torch.float32

    def memory_used_decode(self, shape, dtype):
        return 1

    def decode(self, samples_in, vae_options=None):
        """复刻 comfy.sd.VAE.decode：支持 chunked IO（有 decode_output_shape）与普通两段式。"""
        vae_options = vae_options or {}
        self.calls += 1
        fsm = self.first_stage_model
        if hasattr(fsm, "decode_output_shape"):
            out = torch.empty(fsm.decode_output_shape(samples_in.shape, **vae_options),
                              dtype=self.vae_output_dtype())
            fsm.decode(samples_in, output_buffer=out, **vae_options)
        else:
            out = fsm.decode(samples_in, **vae_options)
        return out.to(self.output_device).movedim(1, -1)


def make_case(frames, h=16, w=24):
    kf = keyframes_of(frames)
    latent = torch.zeros(1, 4, len(kf), 2, 3)
    for i in range(len(kf)):
        latent[:, :, i] = float(i)
    lq = torch.rand(frames, h, w, 3)
    return latent, lq


def reference(vae, latent, lq, detail=1.0):
    dec = vae.decode(latent, vae_options={"lq_images": lq, "detail": detail})
    return dec.reshape(-1, *dec.shape[-3:])


def main():
    print(f"python {sys.version.split()[0]} | torch {torch.__version__}")
    plugin = load_plugin()
    fn = plugin._relayvsr_decode_flash
    print(f"plugin loaded: {os.path.basename(plugin.__file__)}")
    print(f"默认段长: {plugin._RELAY_DECODE_SEG_WINDOWS} 窗口 "
          f"(上限 {plugin._RELAY_DECODE_SEG_MAX_FRAMES} 帧/段)\n")

    ok = 0
    fail = 0

    def check(name, frames, seg=None, fail_over=None, h=16, w=24):
        nonlocal ok, fail
        latent, lq = make_case(frames, h, w)
        # 参考值始终用「不注入故障」的解码器跑整段
        ref_vae = FakeVAE(FakeFlash(h_lat=latent.shape[3], w_lat=latent.shape[4]))
        ref = reference(ref_vae, latent, lq)
        vae2 = FakeVAE(FakeFlash(h_lat=latent.shape[3], w_lat=latent.shape[4], fail_over_frames=fail_over))
        got = fn(vae2, latent, lq, 1.0, seg_windows=seg)
        same_shape = tuple(ref.shape) == tuple(got.shape)
        same_val = same_shape and torch.equal(ref, got)
        bad = 0
        if same_shape:
            diff = (ref - got).abs().reshape(ref.shape[0], -1).max(dim=1).values
            bad = int((diff > 0).sum())
        status = "PASS" if (same_shape and same_val) else "FAIL"
        if status == "PASS":
            ok += 1
        else:
            fail += 1
        print(f"[{status}] {name:<34} frames={frames:>3} seg={str(seg):>4} "
              f"单次调用={vae2.calls}段 shape={tuple(got.shape)} 不一致帧={bad}")

    # 1) 各种帧数 / 段长的组合
    for frames in (3, 5, 16, 31, 46, 61, 90, 288):
        for seg in (1, 2, 4, 100):
            check(f"等效性 f={frames}", frames, seg=seg)

    # 2) 模拟显存不足：单次超过 25 帧就报错，看二分重试能否兜住
    check("OOM 二分重试", 288, seg=4, fail_over=25)

    # 3) 退化：first_stage_model 不认 decode_output_shape -> 走 plain()
    latent, lq = make_case(46)
    ref = reference(FakeVAE(FakeFlash(h_lat=latent.shape[3], w_lat=latent.shape[4])), latent, lq)

    class BareFlash:
        """只有 decode、没有 decode_output_shape，模拟不认识 chunked IO 的老实现。"""

        def __init__(self, h_lat, w_lat):
            self._inner = FakeFlash(h_lat=h_lat, w_lat=w_lat)

        def decode(self, x, lq_images=None, detail=1.0):
            return self._inner.decode(x, lq_images=lq_images, detail=detail)

    vae_plain = FakeVAE(BareFlash(latent.shape[3], latent.shape[4]))
    try:
        got = fn(vae_plain, latent, lq, 1.0, seg_windows=2)
        good = torch.equal(ref, got)
    except Exception as e:  # noqa: BLE001
        good = False
        print(f"  plain() 兜底报错: {type(e).__name__}: {e}")
    print(f"[{'PASS' if good else 'FAIL'}] {'无 decode_output_shape 兜底':<34} frames= 46 seg=   2")
    ok, fail = (ok + 1, fail) if good else (ok, fail + 1)

    print(f"\n结果: {ok} 通过 / {fail} 失败")
    return 0 if fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())