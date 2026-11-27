"""BSAI adapter: ReCaVSR (one-step streaming Wan2.2 VSR) over a ComfyUI IMAGE batch.

Upstream runs as a video node: it reads blocks of frames from a file and encodes the result
into an mp4 as it goes. The BSAI upscale node works on IMAGE tensors, so this adapter keeps the
same streaming core (block schedule, rolling KV cache, FlashDecoder) and instead of writing a
video it collects the decoded uint8 frames of every block and returns one IMAGE tensor.

Weights: ComfyUI/models/recavsr/{transformer*.safetensors, prompt.safetensors,
flashdecoder.safetensors}. The prompt and the decoder are read from the folder the chosen
transformer lives in, exactly like the upstream loader.
"""
import gc
import logging
import os
import time

import numpy as np
import torch

import comfy.model_management
import comfy.utils
import folder_paths

from .loader import load
from .session import (DecoderStream, VideoStream, adain_color_fix, block_schedule, padded_size,
                      prepare_block, scaled_size, upscale_frames, wavelet_color_fix)

log = logging.getLogger("BSAI.ReCaVSR")

FOLDER = "recavsr"
ACTIVATION_BYTES_PER_TOKEN = int(2.6 * 1024 * 1024)  # peak minus weights, measured at 416 and 1612 tokens
KV_BYTES_PER_TOKEN = 66 * 2 * 3072 * 2  # the router keeps 66 planes of bf16 keys and values over the 30 blocks
LQ_CHUNK_SAVING_PER_TOKEN = int(0.66 * 1024 * 1024)
LQ_CHUNK_FRAMES = 4

_CACHE = {}  # path -> (ReCaVSR model set); only the last one stays loaded


# ---------------------------------------------------------------------------
# weights discovery
# ---------------------------------------------------------------------------
def model_dir():
    return os.path.join(folder_paths.models_dir, FOLDER)


def model_files():
    """All transformer files in models/recavsr, the int8 ConvRot one first (it is what 8-16 GB cards want)."""
    folder = model_dir()
    if not os.path.isdir(folder):
        return []
    names = [f for f in os.listdir(folder) if f.lower().endswith(".safetensors")]
    heads = {"transformer": [], "transformer_int8_convrot": [], "prompt": [], "flashdecoder": []}
    for name in names:
        base = os.path.splitext(name)[0].lower()
        if base in heads:
            heads[base].append(name)
    order = heads["transformer_int8_convrot"] + heads["transformer"]
    others = sorted(n for n in names if n not in order and os.path.splitext(n)[0].lower() not in heads)
    return order + others


def default_model(files=None):
    files = model_files() if files is None else files
    if not files:
        return None
    for name in files:
        if "int8" in name.lower():
            return name
    return files[0]


def _weights_summary():
    folder = model_dir()
    return ", ".join(sorted(os.listdir(folder))) if os.path.isdir(folder) else "<missing models/recavsr>"


# ---------------------------------------------------------------------------
# model load (cached: the transformer + decoder stay in RAM, as the upstream loader node does)
# ---------------------------------------------------------------------------
def _load_model(transformer_file):
    folder = model_dir()
    path = transformer_file if os.path.isabs(transformer_file) else os.path.join(folder, transformer_file)
    if not os.path.isfile(path):
        raise RuntimeError(
            "ReCaVSR transformer not found:\n"
            f"  Missing: {path}\n"
            "  Download: https://huggingface.co/PedroMarinhoDev/ReCaVSR-ComfyUI\n"
            f"  Place in: {folder}\n"
            f"  Found: {_weights_summary()}"
        )
    key = os.path.abspath(path)
    cached = _CACHE.get("model")
    if cached is not None and cached[0] == key:
        return cached[1]
    for name in ("prompt.safetensors", "flashdecoder.safetensors"):
        if not os.path.isfile(os.path.join(os.path.dirname(path), name)):
            raise RuntimeError(
                f"{name} is missing next to {path}; download it into {os.path.dirname(path)}\n"
                f"  Found: {_weights_summary()}"
            )
    if cached is not None:  # drop the previous file's weights before loading another
        _CACHE.clear()
        gc.collect()
    started = time.perf_counter()
    model = load(
        path,
        os.path.join(os.path.dirname(path), "flashdecoder.safetensors"),
        os.path.join(os.path.dirname(path), "prompt.safetensors"),
    )
    _CACHE["model"] = (key, model)
    log.info("ReCaVSR: %s (%s) loaded in %.1f s", os.path.basename(path), model.precision,
             time.perf_counter() - started)
    return model


# ---------------------------------------------------------------------------
# helpers copied from the upstream node layer
# ---------------------------------------------------------------------------
def _finish(rgb, frames, color_fix):
    """Decoded frames [T, 3, H, W] in [-1, 1] on the device, colour fixed against the input frames,
    as uint8 [T, H, W, 3]."""
    if color_fix == "wavelet":
        x = wavelet_color_fix(rgb, frames)
    else:
        if color_fix == "adain":
            rgb = adain_color_fix(rgb, upscale_frames(frames, rgb.shape[-2:]).to(rgb.device))
        x = (rgb.float().clamp(-1, 1) + 1) * 0.5
    return x.clamp(0, 1).mul(255).round().to(torch.uint8).permute(0, 2, 3, 1).contiguous().cpu().numpy()


def activation_bytes(height, width, kv_offload=False, lq_chunk=False):
    per_token = (ACTIVATION_BYTES_PER_TOKEN - (KV_BYTES_PER_TOKEN if kv_offload else 0)
                 - (LQ_CHUNK_SAVING_PER_TOKEN if lq_chunk else 0))
    return (height // 32) * (width // 32) * per_token


# ---------------------------------------------------------------------------
# main entry
# ---------------------------------------------------------------------------
def upscale_images(images, scale=4.0, model_file=None, color_fix="none", seed=42, kernels="fast",
                   kv_offload=False):
    """Run ReCaVSR over IMAGE [T, H, W, 3] in [0, 1]; returns IMAGE [T, H*scale, W*scale, 3] in [0, 1]."""
    if images is None or images.shape[0] == 0:
        raise ValueError("ReCaVSR needs at least one frame")
    model_file = model_file or default_model()
    if not model_file:
        raise RuntimeError("ReCaVSR weights missing: put transformer*.safetensors, prompt.safetensors and "
                           f"flashdecoder.safetensors into {model_dir()}")
    color_fix = "none" if color_fix not in ("none", "adain", "wavelet") else color_fix
    kernels = "exact" if kernels not in ("fast", "exact") else kernels
    frames = images.clamp(0, 1).mul(255).round().to(torch.uint8).cpu().numpy()
    total, in_h, in_w = int(frames.shape[0]), int(frames.shape[1]), int(frames.shape[2])
    size = scaled_size(in_h, in_w, float(scale))
    height, width = padded_size(*size)
    blocks = list(block_schedule(total))
    model = _load_model(model_file)

    # fit the activations to the card: whole blocks when they fit, else the input projection a few
    # frames at a time, else the attention history in RAM too (upstream's own heuristic)
    card = comfy.model_management.get_total_memory(model.transformer.load_device) * 0.85
    lq_chunk = activation_bytes(height, width, kv_offload) > card
    if lq_chunk and not kv_offload and activation_bytes(height, width, False, True) > card:
        kv_offload = True
        log.info("ReCaVSR: %dx%d does not fit this card's VRAM otherwise: attention history in RAM",
                 size[1], size[0])
    need = activation_bytes(height, width, kv_offload, lq_chunk)
    if need > card:
        fits = float(scale) * (card / need) ** 0.5
        raise ValueError(
            f"ReCaVSR at {size[1]}x{size[0]} needs about {need / 2**30:.0f} GiB of VRAM for activations even "
            f"streamed; this card has {card / 0.85 / 2**30:.0f} GiB. Lower scale to about {fits:.2f} or less, "
            "or upscale a smaller input."
        )
    log.info("ReCaVSR: %d frames %dx%d -> %dx%d (x%g; model size %dx%d), %d blocks, %s transformer, %s kernels, "
             "colour fix %s%s", total, in_w, in_h, size[1], size[0], float(scale), width, height,
             len(blocks), model.precision, kernels, color_fix, ", attention history in RAM" if kv_offload else "")

    model.transformer.model.lq_proj.chunk = LQ_CHUNK_FRAMES if lq_chunk else 0
    patchers = model.patchers()
    comfy.model_management.load_models_gpu(patchers, memory_required=need)
    device = model.transformer.load_device
    if kernels == "fast" and device.type != "cuda":  # fused adaln / RoPE live in comfy-kitchen's CUDA kernels
        log.warning("ReCaVSR: kernels=fast needs CUDA; running the exact reference path on %s instead", device)
        kernels = "exact"
    # If another process already sits on most of the card, ComfyUI's allocator falls back to system memory and
    # every step runs an order of magnitude slower; say where the weights actually are so that is diagnosable.
    log.info("ReCaVSR: transformer on %s, decoder on %s",
             next(model.transformer.model.parameters()).device,
             next(model.decoder.model.parameters()).device)
    sync = torch.cuda.synchronize if device.type == "cuda" else (lambda device: None)
    decoded = []
    started = time.perf_counter()
    transformer_time = decoder_time = 0.0
    with comfy.model_management.cuda_device_context(device):
        stream = VideoStream(model.transformer.model, model.prompt, height, width, int(seed), device, kernels,
                             torch.device("cpu") if kv_offload else None)
        decode = DecoderStream(model.decoder.model, model.latent_format, device, torch.bfloat16, kernels)
        for number, (start, valid, block) in enumerate(blocks, 1):
            lq = prepare_block(frames, start, valid, block, size, device)
            t0 = time.perf_counter()
            latent = stream.step(lq)
            sync(device)
            t1 = time.perf_counter()
            offset, remaining = start, valid
            for rgb in decode.step(latent, lq):
                take = min(remaining, rgb.shape[2])
                if take:
                    decoded.append(_finish(rgb[0, :, :take, :size[0], :size[1]].transpose(0, 1),
                                           frames[offset:offset + take], color_fix))
                    offset += take
                    remaining -= take
            sync(device)
            t2 = time.perf_counter()
            transformer_time += t1 - t0
            decoder_time += t2 - t1
            del lq, latent
            print(f"[BSAI-H3-upscale] ReCaVSR block {number}/{len(blocks)}: {valid} frames, "
                  f"transformer {(t1 - t0) * 1000:.0f} ms, decode {(t2 - t1) * 1000:.0f} ms", flush=True)
    del stream, decode
    sync(device)
    elapsed = time.perf_counter() - started
    log.info("ReCaVSR: %d frames in %.1f s (%.2f fps): transformer %.1f s, decode %.1f s",
             total, elapsed, total / elapsed, transformer_time, decoder_time)
    if not decoded:
        raise RuntimeError("ReCaVSR produced no frames")
    out = decoded[0] if len(decoded) == 1 else np.concatenate(decoded, axis=0)
    del decoded
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return torch.from_numpy(np.ascontiguousarray(out)).float().div_(255.0)
