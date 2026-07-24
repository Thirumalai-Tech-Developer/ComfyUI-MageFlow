# ComfyUI-MageFlow (fixed)

ComfyUI nodes for Microsoft's [Mage-Flow](https://huggingface.co/microsoft/Mage-Flow-Turbo) /
Mage-Flow-Edit models, wrapping Microsoft's own `mage_flow` pipeline
directly rather than trying to load the checkpoint through ComfyUI's
generic single-file loader.

## Why this exists

The original `ComfyUI-MageFlow` node (by starsFriday) calls
`comfy.sd.load_diffusion_model()` on a Mage-Flow safetensors file.
ComfyUI's generic architecture auto-detector mis-identifies Mage-Flow's
transformer as a standard Qwen-Image checkpoint (they share key naming
but not dimensions) and initializes it with the wrong config, causing:

```
RuntimeError: Error(s) in loading state_dict for QwenImageTransformer2DModel:
    size mismatch for txt_norm.weight: copying a param with shape torch.Size([2560])
    from checkpoint, the shape in current model is torch.Size([3584]).
```

Mage-Flow's transformer (NR-MMDiT) isn't a diffusers built-in class --
it's Microsoft's own custom model in their `mage_flow` package, and is
only correctly loadable through `MageFlowPipeline.from_pretrained(...)`.
This node pack does exactly that, so the model loads with its real,
correct configuration every time.

## Install

1. Clone this repo into `ComfyUI/custom_nodes/`:
   ```bash
   cd ComfyUI/custom_nodes
   git clone <your-fork-url> ComfyUI-MageFlow
   ```

2. Install `mage_flow` itself (no-deps, then its pinned dependencies):
   ```bash
   pip install "git+https://github.com/microsoft/Mage.git#subdirectory=mage_flow" --no-deps
   pip install -r ComfyUI-MageFlow/requirements.txt
   ```

3. Restart ComfyUI.

## Nodes

- **Mage-Flow Loader (official pipeline)** -- loads a `microsoft/Mage-Flow-*`
  checkpoint via `mage_flow`'s own `MageFlowPipeline.from_pretrained`.
  Downloads from the Hugging Face Hub automatically on first use, or point
  `model_id_override` at a local folder (recommended for repeated runs --
  use `huggingface-cli download microsoft/Mage-Flow-Turbo --local-dir ...`
  first).
- **Mage-Flow Generate (Text-to-Image)** -- text-to-image generation for
  the generation checkpoints (`Mage-Flow`, `Mage-Flow-Base`, `Mage-Flow-Turbo`).
- **Mage-Flow Edit (Instruction Editing)** -- instruction-based image
  editing for the edit checkpoints (`Mage-Flow-Edit*`). Takes an IMAGE
  input plus a natural-language instruction.
- **Mage-Flow Unload Pipeline** -- frees VRAM by evicting a cached
  pipeline. Useful on memory-constrained multi-GPU setups when switching
  between checkpoints.

## FP8 support

Microsoft has not (as of this writing) published pre-quantized fp8
checkpoints for Mage-Flow. Instead, `MageFlowLoader`'s `quantization`
widget applies **post-load weight-only fp8 quantization** to the
transformer using [`torchao`](https://github.com/pytorch/ao)
(`fp8_e4m3` or `fp8_e5m2`). This requires `pip install torchao` and a
GPU with fp8 support (Ada/Hopper or newer -- **not** Turing/T4, which
lacks native fp8 tensor-core paths and will silently fall back to full
precision or error depending on your torchao version).

If quantization fails for any reason, the loader logs a warning and
continues at the pipeline's native dtype rather than crashing the whole
generation.

## Turbo settings

For the 4-step Turbo checkpoints, Microsoft's documented defaults are
`steps=4`, `cfg=1.0`. Higher step counts / cfg values are supported for
Base and RL-aligned checkpoints (Base: ~30 steps; RL: ~20 steps).

## Known limitations

- `model_id_override` must point at a full diffusers-style repo
  (`transformer/`, `vae/`, `text_encoder/`, `scheduler/` subfolders) --
  single merged `.safetensors` files converted for the old broken loader
  will **not** work with this pack, since they don't match the folder
  structure `from_pretrained` expects.
- Native-resolution / extreme aspect ratios (e.g. 4:1) are supported by
  the underlying pipeline, but very large sizes may exceed VRAM on
  cards below ~16GB even with `low_vram=True`.
- Multi-GPU: pick a specific `device` (`cuda:0` / `cuda:1`) per loader
  instance rather than relying on ComfyUI's `MultiGPU_WorkUnits` CFG
  split -- `mage_flow`'s pipeline manages its own device placement and
  isn't part of ComfyUI's ModelPatcher system, so it doesn't participate
  in cfg-split dispatch.

## Credit

Model: Microsoft (`microsoft/Mage-Flow-Turbo` et al., MIT license).
This node pack only wires their official pipeline into ComfyUI.
