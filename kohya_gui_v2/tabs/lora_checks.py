"""benfy95 build: the classic LoRA tab's pre-start checks and ComfyUI save, for v2.

Both reuse the classic GUI's own code (kohya_gui/lora_gui.py, common_gui.py,
comfy_lora_convert.py), so the two GUIs refuse and convert the same things.
"""

from kohya_gui.common_gui import replica_settings_problems
from kohya_gui.comfy_lora_convert import COMFY_CONVERTERS
from kohya_gui.lora_gui import build_comfy_conversion_step, moss_image_settings_problem

# The LoRA types sd-scripts has a ComfyUI converter for (Anima, HunyuanImage).
COMFY_LORA_TYPES = frozenset(COMFY_CONVERTERS)

REPLICA_ARCHS = frozenset({"anima", "moss_image"})


def _cache_te(values: dict) -> bool:
    return bool(
        values.get("cache_text_encoder_outputs")
        or values.get("cache_text_encoder_outputs_to_disk")
    )


def lora_start_problems(values: dict, arch_key: str) -> list[str]:
    """What stops this run from starting, as the classic GUI words it."""
    problems = []
    if arch_key == "moss_image":
        problem = moss_image_settings_problem(
            text_encoder=values.get("text_encoder"),
            vae=values.get("vae"),
            bucket_reso_steps=values.get("bucket_reso_steps"),
            blocks_to_swap=values.get("blocks_to_swap"),
            unsloth_offload_checkpointing=values.get("unsloth_offload_checkpointing"),
            cpu_offload_checkpointing=values.get("cpu_offload_checkpointing"),
            block_swap_h2d_only=values.get("block_swap_h2d_only"),
            gradient_checkpointing=values.get("gradient_checkpointing"),
            attn_mode=values.get("attn_mode"),
            split_attn=values.get("split_attn"),
            compile=values.get("compile"),
            mixed_precision=values.get("mixed_precision"),
            cache_text_encoder_outputs=_cache_te(values),
            shuffle_caption=values.get("shuffle_caption"),
        )
        if problem:
            problems.append(problem)
    if arch_key == "anima" and values.get("compile") and values.get("torch_compile"):
        problems.append(
            "Per-block Torch Compile and Legacy Torch Compile cannot both be "
            "enabled at the same time."
        )
    if arch_key in REPLICA_ARCHS:
        problems += replica_settings_problems(
            values.get("replica_devices"),
            cache_latents=bool(
                values.get("cache_latents") or values.get("cache_latents_to_disk")
            ),
            cache_text_encoder_outputs=_cache_te(values),
            train_unet_only=bool(values.get("network_train_unet_only")),
            gpu_ids=values.get("gpu_ids") or "",
        )
    return problems


def lora_on_finish(values: dict, arch_key: str):
    """The classic GUI's after-training ComfyUI conversion, or None."""
    return build_comfy_conversion_step(
        enabled=values.get("convert_lora_to_comfy"),
        lora_type=values.get("LoRA_type"),
        save_model_as=values.get("save_model_as"),
        output_dir=values.get("output_dir"),
        output_name=values.get("output_name"),
    )
