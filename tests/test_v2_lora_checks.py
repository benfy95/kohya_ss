"""GUI v2's LoRA tab runs the classic GUI's pre-start checks and ComfyUI save
(benfy95 build, kohya_gui_v2/tabs/lora_checks.py)."""

from unittest.mock import patch

import pytest

from kohya_gui_v2.legacy_import import import_legacy
from kohya_gui_v2.tabs import lora_checks
from kohya_gui_v2.tabs.lora_checks import lora_on_finish, lora_start_problems
from kohya_gui_v2.tabs.lora_fields import LORA_REGISTRY

MOSS_OK = {
    "text_encoder": "te.safetensors",
    "vae": "vae.safetensors",
    "bucket_reso_steps": 64,
    "blocks_to_swap": 0,
    "gradient_checkpointing": True,
    "attn_mode": "torch",
    "mixed_precision": "bf16",
}


def test_good_moss_settings_pass():
    assert lora_start_problems(MOSS_OK, "moss_image") == []


def test_moss_without_text_encoder_is_refused():
    problems = lora_start_problems({**MOSS_OK, "text_encoder": ""}, "moss_image")
    assert problems == ["MOSS-Image requires the Qwen3.5-9B text encoder path."]


def test_moss_bucket_steps_must_be_multiple_of_16():
    problems = lora_start_problems({**MOSS_OK, "bucket_reso_steps": 24}, "moss_image")
    assert "multiple of 16" in problems[0]


def test_moss_shuffle_caption_with_cached_text_encoder_is_refused():
    values = {**MOSS_OK, "shuffle_caption": True, "cache_text_encoder_outputs": True}
    assert "Shuffle caption" in lora_start_problems(values, "moss_image")[0]


def test_anima_both_compiles_refused():
    problems = lora_start_problems({"compile": True, "torch_compile": True}, "anima")
    assert "Torch Compile" in problems[0]
    assert lora_start_problems({"compile": True}, "anima") == []


def test_replica_needs_caches_and_unet_only():
    problems = lora_start_problems({"replica_devices": "1"}, "anima")
    assert len(problems) == 3
    ok = {
        "replica_devices": "1",
        "cache_latents": True,
        "cache_text_encoder_outputs": True,
        "network_train_unet_only": True,
    }
    assert lora_start_problems(ok, "anima") == []


def test_other_architectures_are_not_checked():
    assert lora_start_problems({"text_encoder": "", "compile": True}, "sdxl") == []


def test_comfy_save_field_and_classic_config():
    spec = LORA_REGISTRY["convert_lora_to_comfy"]
    assert spec.gui_only and spec.archs == {"anima", "hunyuan_image"}
    result = import_legacy(
        {"LoRA_type": "Anima", "anima_checkbox": True, "convert_lora_to_comfy": True},
        "lora",
    )
    assert result.values["convert_lora_to_comfy"] is True


def test_comfy_save_step_follows_the_classic_rules():
    values = {
        "convert_lora_to_comfy": True,
        "LoRA_type": "Anima",
        "save_model_as": "safetensors",
        "output_dir": "out",
        "output_name": "lora",
    }
    assert callable(lora_on_finish(values, "anima"))
    assert lora_on_finish({**values, "convert_lora_to_comfy": False}, "anima") is None
    assert lora_on_finish({**values, "save_model_as": "ckpt"}, "anima") is None
    assert lora_on_finish({**values, "LoRA_type": "Kohya LoKr"}, "anima") is None
    with patch.object(lora_checks, "build_comfy_conversion_step") as step:
        lora_on_finish(values, "anima")
    assert step.call_args.kwargs == {
        "enabled": True,
        "lora_type": "Anima",
        "save_model_as": "safetensors",
        "output_dir": "out",
        "output_name": "lora",
    }


def test_open_names_only_ignored_settings_that_matter(tmp_path):
    """v1 saves every architecture's section; opening an Anima config must not
    list the Flux / HunyuanImage / Lumina / MOSS / SD3 ones, nor settings that
    are off, nor v1's model picker. A set, unknown key is still named."""
    import json

    from kohya_gui_v2.tab_builder import load_form_file

    cfg = {
        "LoRA_type": "Anima",
        "anima_checkbox": True,
        "model_list": "custom",
        "hunyuan_attn_mode": "torch",
        "lumina_discrete_flow_shift": 6,
        "moss_cache_text_encoder_outputs": True,
        "sd3_text_encoder_batch_size": 1,
        "flux1_cache_text_encoder_outputs": False,
        "lowvram": False,
        "double_blocks_to_swap": 0,
        "my_custom_setting": "on",
    }
    path = tmp_path / "anima.json"
    path.write_text(json.dumps(cfg), encoding="utf-8")
    _, arch, ignored = load_form_file(LORA_REGISTRY, "lora", "sd15", str(path))
    assert arch == "anima"
    assert ignored == ["my_custom_setting"]


def test_open_multires_config_keeps_adaptive_noise_scale_at_zero(tmp_path):
    """A v1 config with noise_offset_type Multires: v2 ignores the Original
    noise options, as v1 does, but must put their defaults on the form. A
    None reached the Adaptive noise scale slider, which showed its minimum
    (-1), and sd-scripts refused the run ("adaptive_noise_scale requires
    noise_offset")."""
    import json

    from kohya_gui_v2.config_io import build_run_config
    from kohya_gui_v2.tab_builder import load_form_file
    from kohya_gui_v2.tabs.lora_fields import derive

    cfg = {
        "LoRA_type": "Anima",
        "anima_checkbox": True,
        "noise_offset_type": "Multires",
        "noise_offset": 0.0357,
        "adaptive_noise_scale": 0,
        "multires_noise_iterations": 6,
        "multires_noise_discount": 0.3,
    }
    path = tmp_path / "anima.json"
    path.write_text(json.dumps(cfg), encoding="utf-8")
    values, arch, _ = load_form_file(LORA_REGISTRY, "lora", "sd15", str(path))
    # No number field the file sets is handed a None (a slider shows its minimum).
    numbers = {
        s.name
        for s in LORA_REGISTRY
        if s.minimum is not None or s.widget.name in ("NUMBER", "SLIDER")
    }
    assert [k for k in numbers & set(values) if values[k] is None] == []
    assert values["adaptive_noise_scale"] == 0
    # The run the form then starts: Multires on, no Original noise options.
    form = {s.name: values.get(s.name, s.default) for s in LORA_REGISTRY}
    form.update(derive(form, arch))
    run = build_run_config(LORA_REGISTRY, form, arch, "lora")
    assert run["multires_noise_iterations"] == 6
    assert "adaptive_noise_scale" not in run
    assert "noise_offset" not in run


@pytest.mark.parametrize(
    "cfg, expected",
    [
        ({"LoRA_type": "MOSS-Image", "moss_image_checkbox": True}, "MOSS-Image"),
        ({"LoRA_type": "Kohya LoKr", "sdxl": True}, "SDXL, LoRA type Kohya LoKr"),
        ({"LoRA_type": "Anima", "anima_checkbox": True}, "Anima, LoRA type Anima"),
        ({"LoRA_type": "Flux1", "flux1_checkbox": True}, "Flux.1, LoRA type Flux1"),
        ({"LoRA_type": "Standard"}, "SD 1.5, LoRA type Standard"),
    ],
)
def test_open_classic_config_names_its_model(tmp_path, cfg, expected):
    import json

    from kohya_gui_v2.tab_builder import classic_config_notice, load_form_file

    path = tmp_path / "old.json"
    path.write_text(json.dumps(cfg), encoding="utf-8")
    values, arch, _ = load_form_file(LORA_REGISTRY, "lora", "sd15", str(path))
    notice = classic_config_notice(str(path), values, arch)
    assert notice.startswith(f"Classic GUI config opened ({expected}")
    assert classic_config_notice(str(tmp_path / "v2.toml"), values, arch) is None


def test_open_classic_text_encoder_lr_zero_stays_unet_only(tmp_path):
    """v1's text_encoder_lr 0 trains the U-Net / DiT only. Opening it in v2
    must not turn it into the field's 0.0001 default."""
    import json

    from kohya_gui_v2.config_io import build_run_config
    from kohya_gui_v2.tab_builder import load_form_file
    from kohya_gui_v2.tabs.lora_fields import derive

    cfg = {"LoRA_type": "Standard", "sdxl": True, "text_encoder_lr": 0, "unet_lr": 1}
    path = tmp_path / "unet_only.json"
    path.write_text(json.dumps(cfg), encoding="utf-8")
    values, arch, _ = load_form_file(LORA_REGISTRY, "lora", "sd15", str(path))
    form = {s.name: values.get(s.name, s.default) for s in LORA_REGISTRY}
    form.update(derive(form, arch))
    run = build_run_config(LORA_REGISTRY, form, arch, "lora")
    assert "text_encoder_lr" not in run
    assert run.get("network_train_unet_only") is True


@pytest.mark.parametrize(
    "attn_mode, xformers, expected",
    [
        ("torch", True, None),  # v1: "torch" is "not picked", xformers decides
        ("torch", False, None),
        ("flash", True, "flash"),
        ("sageattn", False, "sageattn"),
    ],
)
def test_anima_lora_attn_mode_like_v1(attn_mode, xformers, expected):
    """anima_train_network.py lets attn_mode override --xformers, and v1 sends
    Anima's attn_mode only when it is not "torch". v2 sent "torch" always, so
    the xformers box (FlashAttention-2 on Windows) was ignored: an Anima LoRA
    step took 1.9 s instead of 1.3 s on an RTX 3090."""
    from kohya_gui_v2.config_io import build_run_config
    from kohya_gui_v2.tabs.lora_fields import derive

    form = {s.name: s.default for s in LORA_REGISTRY}
    form.update(LoRA_type="Anima", attn_mode=attn_mode, xformers=xformers)
    form.update(derive(form, "anima"))
    run = build_run_config(LORA_REGISTRY, form, "anima", "lora")
    assert run.get("attn_mode") == expected
    assert bool(run.get("xformers")) is xformers
