"""
Steppe generative latent upscaler nodes, vendored into BSAI-H3-upscale-4K (upstream: TensorForger/ComfyUI-Steppe,
MIT; see steppe/LICENSE-upstream). 不再作为独立 custom_nodes 包分发：节点由本插件的 __init__.py 统一注册。

ComfyUI nodes of Steppe generative latent upscalers. Models live in models/latent_upscale_models; released models
are listed even when missing and are downloaded from Hugging Face on first use.

One loader lists the models of every supported VAE latent space (Wan 2.1, FLUX.2); the upscale nodes are shared
and take their latent space from the loaded model. Latent translators (VAE A latents -> VAE B latents of the same
image, e.g. MiniMax-H3-Image -> FLUX.2) follow the same pattern: one translator loader, shared translate nodes that
take the source and target latent spaces from the loaded model. Compatibility rule for saved workflows: never
remove, rename or reorder node inputs or released model names; new inputs only at the end, new models only appended.
"""

import logging
import os
from dataclasses import replace

import torch

import comfy.model_management
import comfy.model_patcher
import comfy.utils
import folder_paths

from .steppe import catalog
from .steppe.hff import compute_raw_immerkaer, quantile_normalize
from .steppe.latent_spaces import LATENT_SPACES, LatentSpace
from .steppe.model import SteppeUpscaler, load_upscaler_file, parse_model_info, read_metadata
from .steppe.sampling import UpscaleSettings, count_model_passes, count_temporal_windows, target_size_of
from .steppe.translation import SteppeTranslator, TranslateSettings, load_translator_file
from .steppe.translation import count_model_passes as count_translator_passes

logger = logging.getLogger("steppe")

MODEL_FOLDER_NAME = "latent_upscale_models"
CATEGORY = "BSAI/H3/Steppe"
UPSCALER_TYPE = "STEPPE_UPSCALER"
TRANSLATOR_TYPE = "STEPPE_TRANSLATOR"
DTYPES = {"bfloat16": torch.bfloat16, "float32": torch.float32}
BYTES_PER_TOKEN_FACTOR = 10
CHUNK_BYTES_FACTOR = 6

HFF_TOOLTIP = (
    "High frequency feature: target sharpness / fine detail of the upscaled result, [0...1] "
    "(Immerkaer estimate, ReLAION calibrated). -1 = no hff, the model decides itself. "
    "Use 'Steppe Measure HFF' to take it from a reference image."
)
GUIDANCE_TOOLTIP = (
    "1-step models: distilled guidance (trained on 1-3 for Wan 2.1, 1-2 for FLUX.2, no extra cost); "
    "1 = off (default, safe and stable), 2 also works well. "
    "Base models: classifier free guidance between hff and negative hff (null by default). Wan 2.1: the hff effect "
    "is subtle, larger values (4-8) are needed for a visible change; FLUX.2 reacts much more strongly to hff. "
    "1 = off (2x faster)."
)
STEPS_TOOLTIP = "Base models only (1-step models ignore it). 0 = recommended: 20 for Wan 2.1, 30 for FLUX.2."
SHIFT_TOOLTIP = "Base models: sigma shift of the sampling schedule. 0 = recommended: 4 for Wan 2.1, 2 for FLUX.2."
TRANSLATOR_HFF_TOOLTIP = (
    "High frequency feature of the target image, [0...1]. -1 = no hff (default: the translators were trained and "
    "benchmarked for it, the source latent already defines the detail)."
)
TRANSLATOR_GUIDANCE_TOOLTIP = (
    "1-step models: distilled guidance (trained on 1-2), only acts with hff >= 0; 1 = off (default). "
    "Base models: classifier free guidance between hff and negative hff; 1 = off (2x faster)."
)
TRANSLATOR_STEPS_TOOLTIP = "Base models only (1-step models ignore it). 0 = recommended: 30 for MiniMax-H3-Image -> FLUX.2."
TRANSLATOR_SHIFT_TOOLTIP = "Base models: sigma shift of the sampling schedule. 0 = recommended: 2 for MiniMax-H3-Image -> FLUX.2."
TEMPORAL_TOOLTIP = (
    "2x frame rate of videos: T -> 1 + 2 (T - 1) latent frames (4T - 3 -> 8T - 7 pixel frames). "
    "Ignored for images and by image-only models (FLUX.2)."
)


def register_model_folder() -> None:
    if MODEL_FOLDER_NAME not in folder_paths.folder_names_and_paths:
        folder_paths.folder_names_and_paths[MODEL_FOLDER_NAME] = (
            [os.path.join(folder_paths.models_dir, MODEL_FOLDER_NAME)],
            {".safetensors"},
        )


def model_directory() -> str:
    return folder_paths.get_folder_paths(MODEL_FOLDER_NAME)[0]


def list_models(task: str = catalog.TASK_UPSCALE) -> list[str]:
    """
    returns:
        local Steppe model files of `task` first (so the default selection is a file that is really on disk),
        then the released models of that task that are still missing (downloaded from Hugging Face on first use)
    """
    register_model_folder()
    local, present = [], set()
    for file_name in folder_paths.get_filename_list(MODEL_FOLDER_NAME):
        # 该目录同时放着 H3 / Kandinsky / LTX 等大量权重：只探测 Steppe 自己的文件，
        # 避免启动时逐个打开上 GB 的 safetensors 元数据。
        if not os.path.basename(file_name).lower().startswith("steppe"):
            continue
        if file_name in catalog.CATALOG_BY_FILE_NAME:
            present.add(file_name)
            local.append(file_name)
            continue
        try:
            path = folder_paths.get_full_path(MODEL_FOLDER_NAME, file_name)
            info = parse_model_info(path, read_metadata(path))
        except Exception:
            continue
        if info is not None and (catalog.TASK_TRANSLATE if info.is_translator else catalog.TASK_UPSCALE) == task:
            local.append(file_name)
    released = [entry.file_name for entry in catalog.CATALOG
                if entry.task == task and entry.file_name not in present]
    return local + released


def resolve_model_path(model_name: str) -> str:
    register_model_folder()
    path = folder_paths.get_full_path(MODEL_FOLDER_NAME, model_name)
    if path is not None:
        return path
    entry = catalog.CATALOG_BY_FILE_NAME.get(model_name)
    if entry is None:
        raise FileNotFoundError(f"{model_name} not found in models/{MODEL_FOLDER_NAME}")
    return catalog.download_model(entry, model_directory())


def make_patcher(model: torch.nn.Module) -> comfy.model_patcher.ModelPatcher:
    return comfy.model_patcher.ModelPatcher(
        model,
        load_device=comfy.model_management.get_torch_device(),
        offload_device=comfy.model_management.unet_offload_device(),
    )


def load_to_gpu(patcher: comfy.model_patcher.ModelPatcher, memory_required: float) -> None:
    try:
        comfy.model_management.load_models_gpu([patcher], memory_required=memory_required, force_full_load=True)
    except TypeError:
        comfy.model_management.load_models_gpu([patcher], memory_required=memory_required)


class SteppeModel:
    """
    Loaded upscaler plus the ComfyUI model patcher that moves it between devices under memory management.
    """

    def __init__(self, upscaler: SteppeUpscaler) -> None:
        self.upscaler = upscaler
        self.patcher = make_patcher(upscaler.model)


class SteppeTranslatorModel:
    """
    Loaded latent translator plus its ComfyUI model patcher.
    """

    def __init__(self, translator: SteppeTranslator) -> None:
        self.translator = translator
        self.patcher = make_patcher(translator.model)


def resolve_dtype(dtype_name: str) -> torch.dtype:
    if dtype_name != "auto":
        return DTYPES[dtype_name]
    device = comfy.model_management.get_torch_device()
    try:
        use_bf16 = comfy.model_management.should_use_bf16(device)
    except Exception:
        use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    return torch.bfloat16 if use_bf16 else torch.float32


class SteppeLoadUpscaler:
    CATEGORY = CATEGORY
    RETURN_TYPES = (UPSCALER_TYPE,)
    RETURN_NAMES = ("upscaler",)
    FUNCTION = "load"
    DESCRIPTION = (
        "Loads a Steppe latent upscaler. Pick a model for the VAE of your workflow: steppe_wan_2_1_* for the Wan 2.1 "
        "VAE (Wan 2.1, Wan 2.2 14B, Qwen-Image, Krea 2), steppe_flux_2_* for the FLUX.2 VAE (FLUX.2 [dev] / [klein], "
        "MOSS-Image). Released models are downloaded from Hugging Face on first use."
    )

    @classmethod
    def INPUT_TYPES(cls) -> dict:
        descriptions = "; ".join(
            f"{entry.file_name}: {entry.description}" for entry in catalog.CATALOG if entry.task == catalog.TASK_UPSCALE
        )
        return {
            "required": {
                "model_name": (list_models(), {"tooltip": f"Missing released models are downloaded. {descriptions}"}),
                "dtype": (["auto", *DTYPES], {"default": "auto", "tooltip": "auto = bfloat16 where supported."}),
            }
        }

    def load(self, model_name: str, dtype: str) -> tuple[SteppeModel]:
        path = resolve_model_path(model_name)
        upscaler = load_upscaler_file(path, resolve_dtype(dtype))
        entry = catalog.CATALOG_BY_FILE_NAME.get(model_name)
        if entry is not None:
            catalog.report_updates(entry.repository, entry.file_name, upscaler.info.version)
        return (SteppeModel(upscaler),)


def estimate_memory(upscaler: SteppeUpscaler, samples_shape: tuple[int, ...], settings: UpscaleSettings) -> float:
    """
    args:
        samples_shape: (B, C, T, H, W) of the latents as handed over
    returns:
        rough peak activation memory in bytes of one sample and temporal window
    """
    source_frames, height, width = samples_shape[2:]
    patch = upscaler.latent_space.patch_size
    height, width = height * patch, width * patch
    if settings.temporal_window > 0:
        source_frames = min(source_frames, settings.temporal_window + settings.temporal_context)
    frames, target_height, target_width = target_size_of((source_frames, height, width), settings.spatial, settings.temporal)
    config = upscaler.model.config
    element_size = torch.finfo(upscaler.model.dtype).bits // 8
    tokens = frames * target_height * target_width
    chunk_tokens = max(target_height * target_width, 65536)
    return element_size * (
        BYTES_PER_TOKEN_FACTOR * tokens * config.width + CHUNK_BYTES_FACTOR * chunk_tokens * config.mlp_hidden
    )


def matches_latent_space(samples: torch.Tensor, space: LatentSpace) -> bool:
    if samples.shape[1] != space.channels:
        return False
    return samples.ndim == 4 or (samples.ndim == 5 and (space.video or samples.shape[2] == 1))


def latent_hint(samples: torch.Tensor, expected: LatentSpace) -> str:
    """
    returns:
        advice for a latent of another latent space than `expected`: matching upscalers or translators, "" if unknown
    """
    if samples.ndim not in (4, 5):
        return ""
    for other in LATENT_SPACES.values():
        if other is expected or not matches_latent_space(samples, other):
            continue
        entries = [entry for entry in catalog.CATALOG if entry.task == catalog.TASK_UPSCALE and entry.latent_space == other.name]
        if entries:
            return f" This looks like a {other.display_name} latent: load a steppe_{other.name}_* upscaler instead."
        translators = [entry for entry in catalog.CATALOG if entry.source_latent_space == other.name]
        if translators:
            targets = " / ".join(sorted({LATENT_SPACES[entry.latent_space].display_name for entry in translators}))
            return (
                f" This looks like a {other.display_name} latent: translate it to {targets} latents with "
                f"'Steppe Translate Latent' first."
            )
    return ""


def check_latent(upscaler: SteppeUpscaler, samples: torch.Tensor) -> None:
    space = upscaler.latent_space
    if samples.ndim in (4, 5) and matches_latent_space(samples, space):
        return
    hint = latent_hint(samples, space)
    raise ValueError(
        f"{upscaler.info.name} upscales {space.display_name} latents ({space.channels} channels; "
        f"{space.compatible_models}), got shape {tuple(samples.shape)}.{hint}"
    )


def run_upscale(model: SteppeModel, latent: dict, settings: UpscaleSettings) -> tuple[dict]:
    upscaler = model.upscaler
    samples = latent["samples"]
    check_latent(upscaler, samples)
    frames = samples.shape[2] if samples.ndim == 5 else 1
    if settings.temporal and frames > 1 and not upscaler.supports_temporal:
        logger.info("Steppe: %s upscales spatially only, temporal is ignored", upscaler.info.name)
    temporal = settings.temporal and frames > 1 and upscaler.supports_temporal
    if not settings.spatial and not temporal:
        logger.warning("Steppe: nothing to upscale (spatial off, temporal off, single frame or image-only model)")
        return (latent,)
    settings = upscaler.resolve_settings(replace(settings, temporal=temporal))
    layout_shape = samples.shape if samples.ndim == 5 else (samples.shape[0], samples.shape[1], 1, *samples.shape[2:])
    memory_required = estimate_memory(upscaler, tuple(layout_shape), settings)
    load_to_gpu(model.patcher, memory_required)
    device = model.patcher.load_device
    total = samples.shape[0] * count_temporal_windows(frames, settings) * count_model_passes(upscaler.model, settings)
    progress_bar = comfy.utils.ProgressBar(total)

    def on_pass() -> None:
        comfy.model_management.throw_exception_if_processing_interrupted()
        progress_bar.update(1)

    upscaled = upscaler.upscale(samples, settings, device, on_pass)
    output = {key: value for key, value in latent.items() if key != "noise_mask"}
    output["samples"] = upscaled.to(comfy.model_management.intermediate_device())
    return (output,)


def optional_hff(value: float) -> float | None:
    return None if value < 0 else value


def optional_positive(value: float) -> float | None:
    """
    0 (or less) = use the recommended value of the model
    """
    return None if value <= 0 else value


def common_inputs() -> dict:
    return {
        "upscaler": (UPSCALER_TYPE,),
        "latent": ("LATENT",),
        "spatial": ("BOOLEAN", {"default": True, "tooltip": "2x height and width."}),
        "temporal": ("BOOLEAN", {"default": False, "tooltip": TEMPORAL_TOOLTIP}),
        "hff": ("FLOAT", {"default": 0.9, "min": -1.0, "max": 1.0, "step": 0.01, "tooltip": HFF_TOOLTIP}),
        "guidance": ("FLOAT", {"default": 1.0, "min": 1.0, "max": 30.0, "step": 0.1, "tooltip": GUIDANCE_TOOLTIP}),
        "steps": ("INT", {"default": 0, "min": 0, "max": 200, "tooltip": STEPS_TOOLTIP}),
        "seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFFFFFFFFFF, "control_after_generate": True}),
    }


class SteppeUpscaleLatent:
    CATEGORY = CATEGORY
    RETURN_TYPES = ("LATENT",)
    FUNCTION = "upscale"
    DESCRIPTION = (
        "2x latent upscaling (spatial) and / or 2x frame rate (temporal, Wan 2.1 models) with a Steppe model. "
        "The result is decoded directly with the VAE, no extra sampling pass needed."
    )

    @classmethod
    def INPUT_TYPES(cls) -> dict:
        return {"required": common_inputs()}

    def upscale(
        self,
        upscaler: SteppeModel,
        latent: dict,
        spatial: bool,
        temporal: bool,
        hff: float,
        guidance: float,
        steps: int,
        seed: int,
    ) -> tuple[dict]:
        settings = UpscaleSettings(
            spatial=spatial,
            temporal=temporal,
            hff=optional_hff(hff),
            guidance=guidance,
            steps=optional_positive(steps),
            seed=seed,
        )
        return run_upscale(upscaler, latent, settings)


class SteppeUpscaleLatentAdvanced:
    CATEGORY = CATEGORY
    RETURN_TYPES = ("LATENT",)
    FUNCTION = "upscale"
    DESCRIPTION = "Steppe latent upscaling with sampler settings and temporal windows for long videos."

    @classmethod
    def INPUT_TYPES(cls) -> dict:
        inputs = common_inputs()
        inputs.update(
            {
                "negative_hff": (
                    "FLOAT",
                    {"default": -1.0, "min": -1.0, "max": 1.0, "step": 0.01, "tooltip": "Base model: hff of the negative guidance branch. -1 = no hff (null)."},
                ),
                "shift": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 20.0, "step": 0.1, "tooltip": SHIFT_TOOLTIP}),
                "noise_scale": (
                    "FLOAT",
                    {"default": -1.0, "min": -1.0, "max": 2.0, "step": 0.01, "tooltip": "Initial noise temperature. -1 = trained default (1.0 with spatial, 0.8 temporal only)."},
                ),
                "temporal_window": (
                    "INT",
                    {"default": 0, "min": 0, "max": 1024, "tooltip": "Source latent frames per window for long videos, 0 = whole clip. Memory is handled without windows too; windows keep long clips closer to the training length (up to 17 source frames)."},
                ),
                "temporal_context": (
                    "INT",
                    {"default": 2, "min": 1, "max": 16, "tooltip": "Overlap frames before every window."},
                ),
            }
        )
        return {"required": inputs}

    def upscale(
        self,
        upscaler: SteppeModel,
        latent: dict,
        spatial: bool,
        temporal: bool,
        hff: float,
        guidance: float,
        steps: int,
        seed: int,
        negative_hff: float,
        shift: float,
        noise_scale: float,
        temporal_window: int,
        temporal_context: int,
    ) -> tuple[dict]:
        settings = UpscaleSettings(
            spatial=spatial,
            temporal=temporal,
            hff=optional_hff(hff),
            guidance=guidance,
            negative_hff=optional_hff(negative_hff),
            steps=optional_positive(steps),
            shift=optional_positive(shift),
            noise_scale=None if noise_scale < 0 else noise_scale,
            seed=seed,
            temporal_window=temporal_window,
            temporal_context=temporal_context,
        )
        return run_upscale(upscaler, latent, settings)


class SteppeMeasureHFF:
    CATEGORY = CATEGORY
    RETURN_TYPES = ("FLOAT",)
    RETURN_NAMES = ("hff",)
    FUNCTION = "measure"
    DESCRIPTION = (
        "High frequency feature of an image or video frames ([0...1], averaged over the batch), "
        "e.g. to match the sharpness of a reference. Measure at the target resolution."
    )

    @classmethod
    def INPUT_TYPES(cls) -> dict:
        return {"required": {"image": ("IMAGE",)}}

    def measure(self, image: torch.Tensor) -> tuple[float]:
        frames = image[..., :3].movedim(-1, 1).float()
        raw = compute_raw_immerkaer(frames).mean(dim=0, keepdim=True)
        value = quantile_normalize(raw).item()
        return (round(value, 3),)


class SteppeLoadTranslator:
    CATEGORY = CATEGORY
    RETURN_TYPES = (TRANSLATOR_TYPE,)
    RETURN_NAMES = ("translator",)
    FUNCTION = "load"
    DESCRIPTION = (
        "Loads a Steppe latent translator: it turns the latents of one VAE into the latents of the same image for "
        "another VAE, decoded directly by that VAE. steppe_h3_to_flux_2_*: MiniMax-H3-Image latents -> FLUX.2 "
        "latents (decode with a FLUX.2 VAE, e.g. the FLUX.2 small decoder). Experimental. Released models are "
        "downloaded from Hugging Face on first use."
    )

    @classmethod
    def INPUT_TYPES(cls) -> dict:
        descriptions = "; ".join(
            f"{entry.file_name}: {entry.description}" for entry in catalog.CATALOG if entry.task == catalog.TASK_TRANSLATE
        )
        return {
            "required": {
                "model_name": (
                    list_models(catalog.TASK_TRANSLATE),
                    {"tooltip": f"Missing released models are downloaded. {descriptions}"},
                ),
                "dtype": (["auto", *DTYPES], {"default": "auto", "tooltip": "auto = bfloat16 where supported."}),
            }
        }

    def load(self, model_name: str, dtype: str) -> tuple[SteppeTranslatorModel]:
        path = resolve_model_path(model_name)
        translator = load_translator_file(path, resolve_dtype(dtype))
        entry = catalog.CATALOG_BY_FILE_NAME.get(model_name)
        if entry is not None:
            catalog.report_updates(entry.repository, entry.file_name, translator.info.version)
        return (SteppeTranslatorModel(translator),)


def estimate_translator_memory(translator: SteppeTranslator, samples_shape: tuple[int, ...]) -> float:
    """
    args:
        samples_shape: (B, C, 1, h, w) of the source latents as handed over
    returns:
        rough peak activation memory in bytes of one sample
    """
    patch = translator.source_space.patch_size
    scale = translator.source_space.spatial_compression // translator.target_space.spatial_compression
    height, width = samples_shape[-2] * patch * scale, samples_shape[-1] * patch * scale
    config = translator.model.config
    element_size = torch.finfo(translator.model.dtype).bits // 8
    tokens = height * width
    chunk_tokens = max(tokens, 65536)
    return element_size * (
        BYTES_PER_TOKEN_FACTOR * tokens * config.width + CHUNK_BYTES_FACTOR * chunk_tokens * config.mlp_hidden
    )


def check_translator_latent(translator: SteppeTranslator, samples: torch.Tensor) -> None:
    space = translator.source_space
    if samples.ndim in (4, 5) and matches_latent_space(samples, space):
        return
    hint = ""
    if samples.ndim in (4, 5) and matches_latent_space(samples, translator.target_space):
        hint = f" This already is a {translator.target_space.display_name} latent: decode or upscale it directly."
    raise ValueError(
        f"{translator.info.name} translates {space.display_name} latents ({space.channels} channels, single image; "
        f"{space.compatible_models}) to {translator.target_space.display_name} latents, got shape "
        f"{tuple(samples.shape)}.{hint}"
    )


def run_translate(model: SteppeTranslatorModel, latent: dict, settings: TranslateSettings) -> tuple[dict]:
    translator = model.translator
    samples = latent["samples"]
    check_translator_latent(translator, samples)
    layout_shape = samples.shape if samples.ndim == 5 else (samples.shape[0], samples.shape[1], 1, *samples.shape[2:])
    settings = translator.resolve_settings(settings)
    load_to_gpu(model.patcher, estimate_translator_memory(translator, tuple(layout_shape)))
    progress_bar = comfy.utils.ProgressBar(samples.shape[0] * count_translator_passes(translator.model, settings))

    def on_pass() -> None:
        comfy.model_management.throw_exception_if_processing_interrupted()
        progress_bar.update(1)

    translated = translator.translate(samples, settings, model.patcher.load_device, on_pass)
    output = {"samples": translated.to(comfy.model_management.intermediate_device())}
    if "batch_index" in latent:
        output["batch_index"] = latent["batch_index"]
    return (output,)


def translate_inputs() -> dict:
    return {
        "translator": (TRANSLATOR_TYPE,),
        "latent": ("LATENT",),
        "hff": ("FLOAT", {"default": -1.0, "min": -1.0, "max": 1.0, "step": 0.01, "tooltip": TRANSLATOR_HFF_TOOLTIP}),
        "guidance": (
            "FLOAT",
            {"default": 1.0, "min": 1.0, "max": 30.0, "step": 0.1, "tooltip": TRANSLATOR_GUIDANCE_TOOLTIP},
        ),
        "steps": ("INT", {"default": 0, "min": 0, "max": 200, "tooltip": TRANSLATOR_STEPS_TOOLTIP}),
        "seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFFFFFFFFFF, "control_after_generate": True}),
    }


class SteppeTranslateLatent:
    CATEGORY = CATEGORY
    RETURN_TYPES = ("LATENT",)
    FUNCTION = "translate"
    DESCRIPTION = (
        "Translates latents of one VAE into latents of another VAE with a Steppe translator (MiniMax-H3-Image -> "
        "FLUX.2). Same resolution, no extra sampling pass: decode the result with the target VAE."
    )

    @classmethod
    def INPUT_TYPES(cls) -> dict:
        return {"required": translate_inputs()}

    def translate(
        self,
        translator: SteppeTranslatorModel,
        latent: dict,
        hff: float,
        guidance: float,
        steps: int,
        seed: int,
    ) -> tuple[dict]:
        settings = TranslateSettings(
            hff=optional_hff(hff), guidance=guidance, steps=optional_positive(steps), seed=seed
        )
        return run_translate(translator, latent, settings)


class SteppeTranslateLatentAdvanced:
    CATEGORY = CATEGORY
    RETURN_TYPES = ("LATENT",)
    FUNCTION = "translate"
    DESCRIPTION = "Steppe latent translation with sampler settings (negative hff, shift, noise temperature)."

    @classmethod
    def INPUT_TYPES(cls) -> dict:
        inputs = translate_inputs()
        inputs.update(
            {
                "negative_hff": (
                    "FLOAT",
                    {"default": -1.0, "min": -1.0, "max": 1.0, "step": 0.01, "tooltip": "Base model: hff of the negative guidance branch. -1 = no hff (null)."},
                ),
                "shift": (
                    "FLOAT",
                    {"default": 0.0, "min": 0.0, "max": 20.0, "step": 0.1, "tooltip": TRANSLATOR_SHIFT_TOOLTIP},
                ),
                "noise_scale": (
                    "FLOAT",
                    {"default": -1.0, "min": -1.0, "max": 2.0, "step": 0.01, "tooltip": "Initial noise temperature. -1 = trained default (1.0)."},
                ),
            }
        )
        return {"required": inputs}

    def translate(
        self,
        translator: SteppeTranslatorModel,
        latent: dict,
        hff: float,
        guidance: float,
        steps: int,
        seed: int,
        negative_hff: float,
        shift: float,
        noise_scale: float,
    ) -> tuple[dict]:
        settings = TranslateSettings(
            hff=optional_hff(hff),
            guidance=guidance,
            negative_hff=optional_hff(negative_hff),
            steps=optional_positive(steps),
            shift=optional_positive(shift),
            noise_scale=None if noise_scale < 0 else noise_scale,
            seed=seed,
        )
        return run_translate(translator, latent, settings)


NODE_CLASS_MAPPINGS = {
    "SteppeLoadUpscaler": SteppeLoadUpscaler,
    "SteppeUpscaleLatent": SteppeUpscaleLatent,
    "SteppeUpscaleLatentAdvanced": SteppeUpscaleLatentAdvanced,
    "SteppeMeasureHFF": SteppeMeasureHFF,
    "SteppeLoadTranslator": SteppeLoadTranslator,
    "SteppeTranslateLatent": SteppeTranslateLatent,
    "SteppeTranslateLatentAdvanced": SteppeTranslateLatentAdvanced,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "SteppeLoadUpscaler": "Load Steppe Upscaler",
    "SteppeUpscaleLatent": "Steppe Upscale Latent",
    "SteppeUpscaleLatentAdvanced": "Steppe Upscale Latent (Advanced)",
    "SteppeMeasureHFF": "Steppe Measure HFF",
    "SteppeLoadTranslator": "Load Steppe Translator",
    "SteppeTranslateLatent": "Steppe Translate Latent",
    "SteppeTranslateLatentAdvanced": "Steppe Translate Latent (Advanced)",
}
