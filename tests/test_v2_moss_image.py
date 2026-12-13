"""GUI v2 trains MOSS-Image LoRA (benfy95 build), like the classic GUI.

A classic MOSS-Image config must open on the moss_image architecture with its
settings, and the run config v2 builds from it must use only keys that
moss_image_train_network.py's own parser declares (sd-scripts ignores an
unknown TOML key without a word, see AGENTS.md).
"""

import importlib
import sys
from pathlib import Path

import pytest

from kohya_gui_v2.config_io import build_run_config
from kohya_gui_v2.legacy_import import import_legacy
from kohya_gui_v2.tabs.lora_fields import LORA_REGISTRY, derive
from kohya_gui_v2.tabs.lora_tab import ARCHITECTURE_SCRIPTS

SD_SCRIPTS = Path(__file__).resolve().parent.parent / "sd-scripts"

# What the classic GUI saves for a MOSS-Image LoRA (its own parameter names).
CLASSIC_MOSS = {
    "LoRA_type": "MOSS-Image",
    "moss_image_checkbox": True,
    "pretrained_model_name_or_path": "D:/m/moss_image_base_bf16.safetensors",
    "moss_text_encoder": "D:/m/qwen3.5-9b.safetensors",
    "moss_vae": "D:/m/flux2_vae.safetensors",
    "moss_max_token_length": 1024,
    "moss_attn_mode": "sdpa",
    "moss_timestep_sampling": "shift",
    "moss_discrete_flow_shift": 3.0,
    "moss_convrot_int8": True,
    "moss_train_text_embedder": True,
    "moss_cache_text_encoder_outputs": True,
    "network_dim": 32,
    "network_alpha": 16,
    "bucket_reso_steps": 64,
    "train_data_dir": "D:/data",
    "output_dir": "D:/out",
    "output_name": "moss_lora",
}


@pytest.fixture(scope="module")
def imported():
    return import_legacy(dict(CLASSIC_MOSS), "lora")


def _run_config(values, arch_key):
    values = dict(values)
    values.update(derive(values, arch_key))
    return build_run_config(LORA_REGISTRY, values, arch_key, "lora")


def test_classic_moss_config_opens_on_moss_image(imported):
    v = imported.values
    assert imported.architecture == "moss_image"
    assert v["LoRA_type"] == "MOSS-Image"
    assert v["text_encoder"] == CLASSIC_MOSS["moss_text_encoder"]
    assert v["vae"] == CLASSIC_MOSS["moss_vae"]
    assert v["moss_max_token_length"] == 1024
    assert v["attn_mode"] == "sdpa"
    assert v["timestep_sampling"] == "shift"
    assert v["convrot_int8"] is True
    assert v["train_text_embedder"] is True
    assert v["cache_text_encoder_outputs"] is True
    # The plain max_token_length is not the MOSS one.
    assert v["max_token_length"] != 1024
    assert not [k for k in imported.unrecognized_keys if k.startswith("moss_")]


def test_moss_image_is_offered_with_its_lora_types():
    assert ARCHITECTURE_SCRIPTS["moss_image"] == "moss_image_train_network.py"
    assert "moss_image" in LORA_REGISTRY["architecture"].choices
    assert LORA_REGISTRY["LoRA_type"].choices_for("moss_image") == [
        "MOSS-Image",
        "Kohya LoHa",
        "Kohya LoKr",
    ]
    # Not offered on the other architectures.
    assert "MOSS-Image" not in LORA_REGISTRY["LoRA_type"].choices_for("sdxl")
    assert "MOSS-Image" not in LORA_REGISTRY["LoRA_type"].choices_for("sd15")


def test_moss_run_config_network(imported):
    run = _run_config(imported.values, "moss_image")
    assert run["network_module"] == "networks.lora_generic"
    assert "train_text_embedder=True" in run["network_args"]
    assert run["text_encoder"] == CLASSIC_MOSS["moss_text_encoder"]
    assert run["moss_max_token_length"] == 1024
    assert "max_token_length" not in run
    assert "clip_skip" not in run


@pytest.mark.parametrize("lora_type", ["Kohya LoHa", "Kohya LoKr"])
def test_native_loha_lokr_on_moss_image(imported, lora_type):
    run = _run_config({**imported.values, "LoRA_type": lora_type}, "moss_image")
    assert run["network_module"] == (
        "networks.loha" if lora_type == "Kohya LoHa" else "networks.lokr"
    )
    assert "train_text_embedder=True" in run["network_args"]


def test_text_embedder_arg_only_for_moss(imported):
    values = {**imported.values, "train_text_embedder": False}
    run = _run_config(values, "moss_image")
    assert "train_text_embedder" not in (run.get("network_args") or "")


def test_moss_run_config_keys_are_known_to_the_trainer(imported):
    sys.path.insert(0, str(SD_SCRIPTS))
    try:
        parser = importlib.import_module("moss_image_train_network").setup_parser()
    finally:
        sys.path.remove(str(SD_SCRIPTS))
    dests = {a.dest for a in parser._actions}
    run = _run_config(imported.values, "moss_image")
    assert sorted(set(run) - dests) == []
