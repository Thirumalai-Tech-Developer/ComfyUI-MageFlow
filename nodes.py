"""
ComfyUI-MageFlow (fixed)
========================

This is a rewrite of the original starsFriday/ComfyUI-MageFlow node pack.

WHY THE ORIGINAL BROKE
-----------------------
The original `MageFlowModelLoader` / `MageFlowAllInOneLoader` called
`comfy.sd.load_diffusion_model()` directly on a Mage-Flow safetensors file.
ComfyUI's generic loader auto-detects architecture from state_dict key
names, and Mage-Flow's transformer shares enough key naming with
Qwen-Image that ComfyUI misidentified it as `QwenImageTransformer2DModel`
and initialized it with *Qwen-Image's* config (hidden_size=3584, from
Qwen2.5-VL-7B) instead of Mage-Flow's real config (hidden_size=2560, from
Qwen3-VL-4B). That's why loading crashed with a tensor shape mismatch.

Mage-Flow's transformer (NR-MMDiT) is not a diffusers built-in class at
all -- it's Microsoft's own custom model, defined in their `mage_flow`
Python package, and only loadable correctly through their own
`MageFlowPipeline.from_pretrained(...)`. There is no publicly documented
way to load it correctly through ComfyUI's generic single-file loader.

THE FIX
-------
Rather than re-implementing NR-MMDiT inside ComfyUI's model system (a
large, error-prone undertaking without direct access to Microsoft's
source), this node pack wraps Microsoft's own `mage_flow` package
directly. ComfyUI nodes here are thin, correct wrappers around:
    from mage_flow import MageFlowPipeline
    pipe = MageFlowPipeline.from_pretrained(model_id)
    pipe.generate(...)

This guarantees the model loads with the exact shapes/config Microsoft
shipped, since their code does the loading -- not ComfyUI's generic
detector.

REQUIREMENTS
------------
This node pack requires the `mage_flow` package to be installed in your
ComfyUI Python environment:

    pip install "git+https://github.com/microsoft/Mage.git#subdirectory=mage_flow" --no-deps
    pip install torch torchvision "transformers>=5.3,<5.6" diffusers==0.38.0 \
        accelerate safetensors huggingface_hub einops pydantic pillow loguru

See requirements.txt / README.md in this repo for full pinned versions.

MODEL WEIGHTS
-------------
Point `model_id` at one of Microsoft's official diffusers-style repos
(each is a self-contained folder with transformer/, vae/, text_encoder/,
scheduler/ subfolders) -- NOT a converted single-file .safetensors:
    microsoft/Mage-Flow-Turbo
    microsoft/Mage-Flow-Base
    microsoft/Mage-Flow           (RL-aligned)
    microsoft/Mage-Flow-Edit-Turbo
    microsoft/Mage-Flow-Edit-Base
    microsoft/Mage-Flow-Edit
These can either be a local path (recommended after `huggingface-cli
download`) or a bare repo id, in which case `from_pretrained` will
download it from the Hugging Face Hub on first use.

FP8 SUPPORT
------------
Native pre-quantized fp8 checkpoints for Mage-Flow are not published by
Microsoft as of this writing. This pack instead applies post-load fp8
weight quantization to the transformer via `torchao`, which is a
supported, general technique for any bf16/fp16 PyTorch model and works
without needing a special pre-converted checkpoint file. See the
`quantization` widget on MageFlowLoader.
"""

import gc
import logging
import os

import numpy as np
import torch

log = logging.getLogger("ComfyUI-MageFlow")

try:
    import folder_paths
except ImportError:
    folder_paths = None


# --------------------------------------------------------------------------
# Shared pipeline cache so repeated generations don't reload from disk.
# Keyed by (model_id, device, quantization) so switching options reloads.
# --------------------------------------------------------------------------
_PIPELINE_CACHE = {}


def _get_device(device_str):
    if device_str == "cuda:1" and torch.cuda.device_count() > 1:
        return "cuda:1"
    if device_str.startswith("cuda") and torch.cuda.is_available():
        return device_str if torch.cuda.is_available() else "cpu"
    return device_str


def _apply_fp8_quantization(pipe, mode):
    """Post-load fp8 weight quantization of the transformer via torchao.

    `mode` is one of: "none", "fp8_e4m3", "fp8_e5m2".
    Falls back with a warning if torchao is unavailable or the op fails --
    generation still proceeds at the pipeline's native dtype.
    """
    if mode == "none":
        return pipe

    try:
        from torchao.quantization import (
            quantize_,
            Float8DynamicActivationFloat8WeightConfig,
            Float8WeightOnlyConfig,
        )
    except ImportError:
        log.warning(
            "[MageFlow] torchao not installed -- skipping fp8 quantization. "
            "Install with: pip install torchao"
        )
        return pipe

    transformer = getattr(pipe, "transformer", None)
    if transformer is None:
        log.warning(
            "[MageFlow] Could not find `pipe.transformer` attribute to "
            "quantize -- skipping fp8 quantization for this pipeline."
        )
        return pipe

    try:
        if mode == "fp8_e4m3":
            config = Float8WeightOnlyConfig(weight_dtype=torch.float8_e4m3fn)
        elif mode == "fp8_e5m2":
            config = Float8WeightOnlyConfig(weight_dtype=torch.float8_e5m2)
        else:
            log.warning(f"[MageFlow] Unknown quantization mode '{mode}', skipping.")
            return pipe

        quantize_(transformer, config)
        log.info(f"[MageFlow] Applied torchao {mode} weight-only quantization to transformer.")
    except Exception as e:
        log.warning(
            f"[MageFlow] fp8 quantization failed ({e!r}) -- continuing "
            f"with unquantized transformer."
        )

    return pipe


def _load_pipeline(model_id, device, dtype_str, quantization, attn_type, low_vram):
    cache_key = (model_id, device, dtype_str, quantization, attn_type, low_vram)
    if cache_key in _PIPELINE_CACHE:
        return _PIPELINE_CACHE[cache_key]

    try:
        from mage_flow import MageFlowPipeline
        from mage_flow.models.mage_flow import ModelConfig
    except ImportError as e:
        raise RuntimeError(
            "The `mage_flow` package is not installed in this ComfyUI "
            "Python environment. Install it with:\n"
            '  pip install "git+https://github.com/microsoft/Mage.git#subdirectory=mage_flow" --no-deps\n'
            "and its dependencies (see this node pack's requirements.txt).\n"
            f"Original import error: {e!r}"
        )

    dtype_map = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    torch_dtype = dtype_map.get(dtype_str, torch.bfloat16)

    # Some backends (e.g. non-flash-attn environments) need SDPA forced
    # before the pipeline loads, or Qwen3-VL text encoder init can fail.
    if attn_type and attn_type != "auto":
        try:
            ModelConfig.model_fields["attn_type"].default = attn_type
            ModelConfig.model_rebuild(force=True)
            log.info(f"[MageFlow] Forced attn_type='{attn_type}' before pipeline load.")
        except Exception as e:
            log.warning(f"[MageFlow] Could not set attn_type override: {e!r}")

    # Clear any previously cached pipeline on this device to free VRAM
    # before loading a new one -- these are large (multi-GB) models.
    for key in list(_PIPELINE_CACHE.keys()):
        if key[1] == device:
            del _PIPELINE_CACHE[key]
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    log.info(f"[MageFlow] Loading pipeline '{model_id}' on {device} (dtype={dtype_str})...")

    load_kwargs = {"torch_dtype": torch_dtype}
    if low_vram:
        # enable_model_cpu_offload / sequential offload names vary by
        # diffusers-style pipeline; try the common ones defensively.
        pass

    pipe = MageFlowPipeline.from_pretrained(model_id, device=device, **load_kwargs)

    if low_vram:
        for method_name in ("enable_model_cpu_offload", "enable_sequential_cpu_offload"):
            method = getattr(pipe, method_name, None)
            if callable(method):
                try:
                    method()
                    log.info(f"[MageFlow] Enabled {method_name} for low-VRAM mode.")
                    break
                except Exception as e:
                    log.warning(f"[MageFlow] {method_name} failed: {e!r}")

    pipe = _apply_fp8_quantization(pipe, quantization)

    _PIPELINE_CACHE[cache_key] = pipe
    return pipe


def _pil_list_to_tensor(pil_images):
    """Convert a list of PIL images to a ComfyUI IMAGE batch tensor [B,H,W,C] float32 0-1."""
    arrays = [np.array(img.convert("RGB")).astype(np.float32) / 255.0 for img in pil_images]
    # Pad to common size if the batch somehow has mixed resolutions
    # (shouldn't happen for a single generate() call, but be defensive).
    max_h = max(a.shape[0] for a in arrays)
    max_w = max(a.shape[1] for a in arrays)
    padded = []
    for a in arrays:
        if a.shape[0] != max_h or a.shape[1] != max_w:
            canvas = np.zeros((max_h, max_w, 3), dtype=np.float32)
            canvas[: a.shape[0], : a.shape[1], :] = a
            padded.append(canvas)
        else:
            padded.append(a)
    batch = np.stack(padded, axis=0)
    return torch.from_numpy(batch)


def _tensor_to_pil(image_tensor):
    """Convert a single ComfyUI IMAGE tensor [1,H,W,C] or [H,W,C] to a PIL image."""
    from PIL import Image

    if image_tensor.dim() == 4:
        image_tensor = image_tensor[0]
    arr = (image_tensor.clamp(0, 1).cpu().numpy() * 255.0).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


MODEL_ID_CHOICES = [
    "microsoft/Mage-Flow-Turbo",
    "microsoft/Mage-Flow-Base",
    "microsoft/Mage-Flow",
    "microsoft/Mage-Flow-Edit-Turbo",
    "microsoft/Mage-Flow-Edit-Base",
    "microsoft/Mage-Flow-Edit",
    "custom (type path in model_id_override)",
]


class MageFlowLoader:
    """Loads a Mage-Flow / Mage-Flow-Edit pipeline via Microsoft's own
    `mage_flow` package. Returns a MAGE_FLOW_PIPE handle used by the
    generate/edit nodes below.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model_id": (MODEL_ID_CHOICES, {"default": "microsoft/Mage-Flow-Turbo"}),
                "device": (["cuda:0", "cuda:1", "cpu"], {"default": "cuda:0"}),
                "dtype": (["bfloat16", "float16", "float32"], {"default": "bfloat16"}),
                "quantization": (["none", "fp8_e4m3", "fp8_e5m2"], {"default": "none"}),
                "attn_type": (["auto", "sdpa", "flash_attention_2", "eager"], {"default": "auto"}),
                "low_vram": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "model_id_override": ("STRING", {"default": "", "multiline": False}),
            },
        }

    RETURN_TYPES = ("MAGE_FLOW_PIPE",)
    RETURN_NAMES = ("pipe",)
    FUNCTION = "load"
    CATEGORY = "MageFlow"

    def load(self, model_id, device, dtype, quantization, attn_type, low_vram, model_id_override=""):
        resolved_id = model_id_override.strip() or model_id
        if resolved_id.startswith("custom"):
            raise ValueError(
                "Selected 'custom' model_id but model_id_override is empty. "
                "Fill in model_id_override with a local path or HF repo id."
            )
        device = _get_device(device)
        pipe = _load_pipeline(resolved_id, device, dtype, quantization, attn_type, low_vram)
        return (pipe,)


class MageFlowGenerate:
    """Text-to-image generation using a loaded Mage-Flow pipeline
    (works with Turbo/Base/RL-aligned generation checkpoints).
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "pipe": ("MAGE_FLOW_PIPE",),
                "prompt": ("STRING", {"multiline": True, "default": ""}),
                "width": ("INT", {"default": 1024, "min": 256, "max": 2048, "step": 64}),
                "height": ("INT", {"default": 1024, "min": 256, "max": 2048, "step": 64}),
                "steps": ("INT", {"default": 4, "min": 1, "max": 100}),
                "cfg": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 20.0, "step": 0.1}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFFFFFF}),
                "batch_size": ("INT", {"default": 1, "min": 1, "max": 8}),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("images",)
    FUNCTION = "generate"
    CATEGORY = "MageFlow"

    def generate(self, pipe, prompt, width, height, steps, cfg, seed, batch_size):
        generator = None
        try:
            device = getattr(pipe, "device", "cuda:0")
            generator = torch.Generator(device=str(device)).manual_seed(seed)
        except Exception:
            generator = None

        prompts = [prompt] * batch_size
        heights = [height] * batch_size
        widths = [width] * batch_size

        gen_kwargs = dict(
            prompts=prompts,
            heights=heights,
            widths=widths,
            steps=steps,
            cfg=cfg,
        )
        if generator is not None:
            gen_kwargs["generator"] = generator

        images = pipe.generate(**gen_kwargs)
        image_tensor = _pil_list_to_tensor(images)
        return (image_tensor,)


class MageFlowEdit:
    """Instruction-based image editing using a loaded Mage-Flow-Edit pipeline."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "pipe": ("MAGE_FLOW_PIPE",),
                "image": ("IMAGE",),
                "instruction": ("STRING", {"multiline": True, "default": ""}),
                "steps": ("INT", {"default": 4, "min": 1, "max": 100}),
                "cfg": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 20.0, "step": 0.1}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFFFFFF}),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("images",)
    FUNCTION = "edit"
    CATEGORY = "MageFlow"

    def edit(self, pipe, image, instruction, steps, cfg, seed):
        generator = None
        try:
            device = getattr(pipe, "device", "cuda:0")
            generator = torch.Generator(device=str(device)).manual_seed(seed)
        except Exception:
            generator = None

        pil_image = _tensor_to_pil(image)

        edit_fn = getattr(pipe, "edit", None) or getattr(pipe, "generate", None)
        if edit_fn is None:
            raise RuntimeError(
                "Loaded pipeline has neither `.edit()` nor `.generate()` -- "
                "unexpected mage_flow API version. Check the mage_flow "
                "package version installed."
            )

        edit_kwargs = dict(
            images=[pil_image],
            instructions=[instruction],
            steps=steps,
            cfg=cfg,
        )
        if generator is not None:
            edit_kwargs["generator"] = generator

        try:
            result = edit_fn(**edit_kwargs)
        except TypeError:
            # Some pipeline versions may name params differently
            # (e.g. `prompts` instead of `instructions`). Retry with the
            # generation-style kwarg names as a fallback.
            edit_kwargs["prompts"] = edit_kwargs.pop("instructions")
            result = edit_fn(**edit_kwargs)

        image_tensor = _pil_list_to_tensor(result)
        return (image_tensor,)


class MageFlowUnload:
    """Frees a cached Mage-Flow pipeline's VRAM. Useful before loading a
    different checkpoint on hardware with limited memory (e.g. dual T4s).
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"pipe": ("MAGE_FLOW_PIPE",)}}

    RETURN_TYPES = ()
    FUNCTION = "unload"
    CATEGORY = "MageFlow"
    OUTPUT_NODE = True

    def unload(self, pipe):
        keys_to_remove = [k for k, v in _PIPELINE_CACHE.items() if v is pipe]
        for k in keys_to_remove:
            del _PIPELINE_CACHE[k]
        del pipe
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        log.info("[MageFlow] Unloaded pipeline and cleared CUDA cache.")
        return ()


NODE_CLASS_MAPPINGS = {
    "MageFlowLoader": MageFlowLoader,
    "MageFlowGenerate": MageFlowGenerate,
    "MageFlowEdit": MageFlowEdit,
    "MageFlowUnload": MageFlowUnload,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "MageFlowLoader": "Mage-Flow Loader (official pipeline)",
    "MageFlowGenerate": "Mage-Flow Generate (Text-to-Image)",
    "MageFlowEdit": "Mage-Flow Edit (Instruction Editing)",
    "MageFlowUnload": "Mage-Flow Unload Pipeline",
}
