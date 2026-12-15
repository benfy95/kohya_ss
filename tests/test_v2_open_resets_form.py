"""benfy95 build: Open loads a config file whole, as the classic GUI does
(common_gui.loaded_field_value). A setting the file does not have goes back to
its default instead of keeping the previous config's value; a preset still
only changes the settings it lists."""

import json

import gradio as gr
import pytest

from kohya_gui_v2.tabs.lora_fields import LORA_REGISTRY

DEFAULTS = {spec.name: spec.default for spec in LORA_REGISTRY}


@pytest.fixture
def lora_fns(tmp_path, monkeypatch):
    from kohya_gui_v2.tabs.lora_tab import lora_tab

    monkeypatch.chdir(tmp_path)
    with gr.Blocks() as demo:
        _, names, _ = lora_tab(headless=True)
    fns = {getattr(f.fn, "__name__", ""): f.fn for f in demo.fns.values()}
    return fns, names


def _updates(result, names):
    return dict(zip(names, result[1 : 1 + len(names)]))


def test_open_json_resets_what_the_file_does_not_have(lora_fns, tmp_path):
    fns, names = lora_fns
    path = tmp_path / "anima.json"
    path.write_text(
        json.dumps({"LoRA_type": "Anima", "anima_checkbox": True, "network_dim": 16}),
        encoding="utf-8",
    )
    updates = _updates(fns["do_open"](str(path)), names)
    assert updates["network_dim"]["value"] == 16
    # Not in the file: its default, not whatever the form held before.
    for name in ("network_alpha", "learning_rate", "moss_image_checkbox", "epoch"):
        if name in updates:
            assert updates[name].get("value", "kept") == DEFAULTS[name], name


def test_a_preset_still_keeps_what_it_does_not_list(lora_fns):
    from kohya_gui_v2.aids import preset_choices
    from kohya_gui_v2.tab_builder import NO_PRESET

    fns, names = lora_fns
    name = next(n for n in preset_choices("lora") if n != NO_PRESET)
    updates = dict(zip(names, fns["do_load_preset"](name)[: len(names)]))
    assert "value" not in updates["output_dir"]  # a preset has no folders
