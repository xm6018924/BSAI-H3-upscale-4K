"""Vendored ReCaVSR streaming VSR runtime, adapted for the BSAI-H3-upscale-4K node.

Source: ComfyUI-ReCaVSR (https://github.com/PedroMarinhoDev/ComfyUI-ReCaVSR), Apache-2.0.
Only the runtime modules are kept (attention / cache / dit / flashdecoder / loader / session);
the upstream node layer (nodes.py, comfy_api V3 schema, PyAV video in/out) is replaced by
engine.py, which runs the same streaming pipeline over an IMAGE batch and returns an IMAGE
batch, so ReCaVSR can live as one engine inside the BSAI upscale node.

Weight files go in ComfyUI/models/recavsr/:
    transformer.safetensors            (bf16, 10.6 GB)
    transformer_int8_convrot.safetensors (int8 ConvRot, 6.2 GB, ~1.5x faster, fits 8 GB cards)
    prompt.safetensors                 (prompt embedding, 4 MB)
    flashdecoder.safetensors           (LQ-conditioned FlashDecoder, 218 MB)
"""
