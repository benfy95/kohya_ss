"""benfy95 build: GUI v2 saves a classic GUI .json (kohya_gui_v2/classic_export.py)
that both GUIs open, so one config file works in either."""

import glob
import json
import time
import os

import pytest

from conftest import (
    FIXTURE_IMAGES,
    build_train_model_kwargs,
    registry_defaults,
    run_train_model_and_load_toml,
)
from kohya_gui import lora_gui
from kohya_gui.redaction import is_secret_key
from kohya_gui_v2.classic_export import (
    classic_base_for,
    classic_config,
    classic_params,
)
from kohya_gui_v2.config_io import build_run_config
from kohya_gui_v2.legacy_import import import_legacy
from kohya_gui_v2.tabs.lora_fields import LORA_REGISTRY, derive
from test_v2_equivalence_lora import RENAME_MAP, STRING_OVERRIDES

ROOT = os.path.dirname(os.path.dirname(__file__))
PRESETS = sorted(
    glob.glob(os.path.join(ROOT, "presets", "lora", "**", "*.json"), recursive=True)
)
IDS = [os.path.basename(p) for p in PRESETS]


def _load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _form(cfg):
    """The v2 form after Open of classic `cfg`: what the file gives, the
    field's default for the rest (tab_builder.load_form_file)."""
    result = import_legacy(cfg, "lora")
    values = {s.name: s.default for s in LORA_REGISTRY}
    values.update({k: result.values[k] for k in result.supplied_keys})
    return values, result.architecture


def _run(values, arch):
    values = dict(values)
    values.update(derive(values, arch))
    return build_run_config(LORA_REGISTRY, values, arch, "lora")


@pytest.mark.parametrize("path", PRESETS, ids=IDS)
def test_unchanged_classic_config_saves_back_as_it_was(path):
    """Open a classic config in v2 and save it, changing nothing: the same file
    (no secrets), classic-only settings such as noise_offset_type included."""
    cfg = _load(path)
    form, arch = _form(cfg)
    out = classic_config(form, arch, base=cfg)
    assert out == {k: v for k, v in sorted(cfg.items()) if not is_secret_key(k)}


@pytest.mark.parametrize("path", PRESETS, ids=IDS)
def test_v2_form_saved_without_base_reopens_to_the_same_run(path):
    """A v2 form (a .toml opened, no classic file behind it) saved as classic
    and opened again in v2 starts the same training run."""
    form, arch = _form(_load(path))
    out = classic_config(form, arch, base=None)
    again = import_legacy(out, "lora")
    assert again.architecture == arch
    assert _run(again.values, arch) == _run(form, arch)


def test_edit_in_v2_changes_only_that_setting():
    cfg = {
        "LoRA_type": "Anima",
        "anima_checkbox": True,
        "noise_offset_type": "Multires",
        "noise_offset": 0.0357,
        "multires_noise_iterations": 6,
        "multires_noise_discount": 0.3,
        "network_dim": 16,
        "anima_attn_mode": "torch",
        "model_list": "custom",
        "xformers": "xformers",
        "epoch": 10,
        "max_train_epochs": 0,
    }
    form, arch = _form(cfg)
    values = {**form, "network_dim": 32, "attn_mode": "sdpa"}
    out = classic_config(values, "anima", base=cfg)
    assert out == {**cfg, "network_dim": 32, "anima_attn_mode": "sdpa"}


def test_new_settings_reach_the_classic_names():
    cfg = {"LoRA_type": "Standard", "sdxl": True, "xformers": "none", "epoch": 4}
    form, arch = _form(cfg)
    values = {
        **form,
        "xformers": False,
        "sdpa": True,
        "max_train_epochs": 12,
        "max_train_steps": 0,
        "lr_warmup_steps": 0.05,
        "multires_noise_iterations": 8,
        "cache_text_encoder_outputs": True,
        "validation_split": 0.1,  # no classic setting: kept under its v2 name
    }
    out = classic_config(values, "sdxl", base=cfg)
    assert out["xformers"] == "sdpa"
    assert (out["epoch"], out["max_train_epochs"]) == (12, 0)
    assert (out["lr_warmup"], out["lr_warmup_steps"]) == (5.0, 0)
    assert out["noise_offset_type"] == "Multires"
    assert out["sdxl_cache_text_encoder_outputs"] is True
    assert out["validation_split"] == 0.1
    assert import_legacy(out, "lora").values["validation_split"] == 0.1


def test_architecture_change_moves_the_model_checkbox():
    cfg = {"LoRA_type": "Standard", "sdxl": True}
    form, arch = _form(cfg)
    values = {**form, "LoRA_type": "Anima"}
    out = classic_config(values, "anima", base=cfg)
    assert out["sdxl"] is False and out["anima_checkbox"] is True


def test_secrets_are_never_saved():
    cfg = {"LoRA_type": "Standard", "huggingface_token": "hf_secret"}
    form, arch = _form(cfg)
    values = {**form, "huggingface_token": "hf_other"}
    assert "huggingface_token" not in classic_config(values, "sd15", base=cfg)
    assert "huggingface_token" not in classic_config(values, "sd15", base=None)


def test_toml_finds_its_classic_file(tmp_path):
    (tmp_path / "a.json").write_text('{"LoRA_type": "Standard"}', encoding="utf-8")
    assert classic_base_for(str(tmp_path / "a.toml")) == {"LoRA_type": "Standard"}
    assert classic_base_for(str(tmp_path / "a.json")) == {"LoRA_type": "Standard"}
    assert classic_base_for(str(tmp_path / "b.toml")) is None


CLASSIC_SAMPLE = [
    p
    for p in PRESETS
    if os.path.basename(p)
    in (
        "SDXL - LoKR v1.0.json",
        "flux1D - adamw8bit fp8.json",
        "sd15 - EDG_LoraOptiSettings.json",
    )
]


@pytest.mark.parametrize("path", CLASSIC_SAMPLE, ids=os.path.basename)
def test_classic_gui_runs_the_saved_file_like_the_original(path, tmp_path):
    """The classic GUI's own train_model builds the same training config from a
    .json v2 saved (no base: from a v2 form) as from the classic config the
    form was opened from. The classic config is complete (every setting, as
    the classic GUI saves it), so no side fills a missing key its own way."""
    original = tmp_path / "original.json"
    original.write_text(json.dumps(_classic_kwargs(path)), encoding="utf-8")
    form, arch = _form(_load(original))
    saved = tmp_path / "saved.json"
    saved.write_text(
        json.dumps(classic_config(form, arch)),
        encoding="utf-8",
    )
    runs = [_classic_run_toml(f, tmp_path / "out") for f in (original, saved)]
    assert runs[1] == runs[0]


# As tests/test_v2_equivalence_lora.py feeds a preset to the classic GUI.
_NUMERIC_FIXUPS = (
    "max_train_steps",
    "max_train_epochs",
    "seed",
    "vae_batch_size",
    "save_every_n_steps",
    "save_every_n_epochs",
    "clip_skip",
    "max_token_length",
    "caption_dropout_every_n_epochs",
    "min_snr_gamma",
    "min_timestep",
    "max_timestep",
    "keep_tokens",
    "lr_warmup",
    "stop_text_encoder_training",
    "epoch",
    "gradient_accumulation_steps",
    "train_batch_size",
    "network_dim",
    "network_alpha",
    "noise_offset",
    "noise_offset_random_strength",
    "adaptive_noise_scale",
    "multires_noise_iterations",
    "multires_noise_discount",
)


def _classic_kwargs(source):
    """Every classic setting of `source`, as the classic GUI's train_model gets it."""
    kwargs = build_train_model_kwargs(
        lora_gui.train_model,
        str(source),
        numeric_fixups=_NUMERIC_FIXUPS,
        string_overrides=STRING_OVERRIDES,
        defaults=registry_defaults(LORA_REGISTRY, RENAME_MAP),
    )
    for key, value in list(kwargs.items()):  # Gradio's Number coercion
        if isinstance(value, str):
            try:
                kwargs[key] = int(value)
            except ValueError:
                try:
                    kwargs[key] = float(value)
                except ValueError:
                    pass
    for key, default in (
        ("bucket_reso_steps", 64),
        ("min_bucket_reso", 256),
        ("max_bucket_reso", 2048),
    ):
        if not kwargs.get(key):
            kwargs[key] = default
    if not kwargs.get("noise_offset_type"):
        kwargs["noise_offset_type"] = "Original"  # the classic GUI's default
    kwargs["pretrained_model_name_or_path"] = ""
    kwargs["train_data_dir"] = FIXTURE_IMAGES
    kwargs["output_name"] = "testout"
    return {k: v for k, v in kwargs.items() if k in classic_params()}


def _classic_run_toml(source, out_dir):
    kwargs = build_train_model_kwargs(lora_gui.train_model, str(source))
    out_dir.mkdir(exist_ok=True)
    # Both runs share out_dir (same path keys); the helper wants one TOML there,
    # and two runs a second apart write two (config_lora-<stamp>.toml).
    for old in out_dir.glob("*.toml"):
        old.unlink()
    kwargs.update(output_dir=str(out_dir), output_name="testout")
    return run_train_model_and_load_toml(lora_gui, kwargs, output_dir=out_dir)


# ------------------------------------------------- the LoRA tab's handlers


@pytest.fixture
def lora_tab_fns(tmp_path, monkeypatch):
    """The v2 LoRA tab's Open / Save / Start handlers, a classic Anima config
    (with settings v2 has no field for) and a valid image folder."""
    import gradio as gr

    from kohya_gui.class_command_executor import CommandExecutor
    from kohya_gui_v2.tabs.lora_tab import lora_tab

    monkeypatch.chdir(tmp_path)
    started = []
    monkeypatch.setattr(
        CommandExecutor, "execute_command", lambda self, **kw: started.append(kw)
    )
    subject = tmp_path / "images" / "10_subject"
    subject.mkdir(parents=True)
    (subject / "a.png").write_bytes(b"")
    (tmp_path / "model.safetensors").write_bytes(b"")
    with gr.Blocks() as demo:
        _, names, components = lora_tab(headless=True)
    fns = {
        getattr(f.fn, "__name__", ""): f.fn
        for f in demo.fns.values()
        if getattr(f.fn, "__name__", "")
        in ("do_open", "do_save", "do_train", "do_add_to_queue")
    }
    cfg = {
        "LoRA_type": "Anima",
        "anima_checkbox": True,
        "pretrained_model_name_or_path": str(tmp_path / "model.safetensors"),
        "anima_qwen3": str(tmp_path / "model.safetensors"),
        "anima_vae": str(tmp_path / "model.safetensors"),
        "train_data_dir": str(tmp_path / "images"),
        "output_dir": str(tmp_path / "out"),
        "output_name": "robin",
        "max_resolution": "1024,1024",
        "noise_offset_type": "Multires",
        "noise_offset": 0.0357,
        "adaptive_noise_scale": 0,
        "multires_noise_iterations": 6,
        "multires_noise_discount": 0.3,
        "text_encoder_lr": 0,
        "unet_lr": 0.0003,
        "network_dim": 16,
        "model_list": "custom",
        "xformers": "xformers",
        "epoch": 10,
        "max_train_epochs": 0,
        "max_train_steps": 0,
    }
    path = tmp_path / "robin.json"
    path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    defaults = [c.value for c in components]
    return fns, names, defaults, cfg, path, started


def _open(fns, names, defaults, path):
    result = fns["do_open"](str(path))
    form = list(defaults)
    for i, update in enumerate(result[1 : 1 + len(names)]):
        if isinstance(update, dict) and "value" in update:
            form[i] = update["value"]
    arch_key, base = result[-2], result[-1]
    return form, arch_key, base


def test_open_then_save_writes_both_files_and_keeps_the_classic_one(lora_tab_fns):
    fns, names, defaults, cfg, path, _ = lora_tab_fns
    form, arch, base = _open(fns, names, defaults, path)
    assert arch == "anima" and base == cfg
    fns["do_save"](arch, str(path), False, True, base, *form)
    assert _load(path) == cfg  # nothing changed: the same classic file
    assert path.with_suffix(".toml").is_file()

    form[names.index("network_dim")] = 32
    fns["do_save"](arch, str(path), False, True, base, *form)
    assert _load(path) == {**cfg, "network_dim": 32}
    # The .toml opens with the .json as its classic base.
    _, _, base_again = _open(fns, names, defaults, path.with_suffix(".toml"))
    assert base_again == {**cfg, "network_dim": 32}


def test_save_without_the_box_writes_only_the_toml(lora_tab_fns):
    fns, names, defaults, cfg, path, _ = lora_tab_fns
    form, arch, base = _open(fns, names, defaults, path)
    toml_path = path.with_name("v2only.toml")
    fns["do_save"](arch, str(toml_path), False, False, base, *form)
    assert toml_path.is_file() and not toml_path.with_suffix(".json").exists()
    assert _load(path) == cfg


def test_start_saves_the_classic_json_in_the_output_folder(lora_tab_fns):
    fns, names, defaults, cfg, path, started = lora_tab_fns
    form, arch, base = _open(fns, names, defaults, path)
    out = path.parent / "out"

    fns["do_train"](arch, True, *form, True, base)  # Print: no .json
    assert not list(out.glob("robin_*.json"))

    fns["do_train"](arch, False, *form, True, base)
    assert len(started) == 1
    (saved,) = out.glob("robin_*.json")
    assert _load(saved) == cfg

    started.clear()
    for f in out.glob("robin_*.json"):
        f.unlink()
    fns["do_train"](arch, False, *form, False, base)  # box off
    assert len(started) == 1 and not list(out.glob("robin_*.json"))


# ------------------------------------------- Add to queue (bmaltais v28.1.0)


@pytest.fixture
def queued(monkeypatch):
    """The runs Add to queue hands the queue (the shared queue is left alone)."""
    from kohya_gui_v2 import tab_builder

    added = []
    monkeypatch.setattr(tab_builder, "add_to_queue", lambda q, run: added.append(run))
    return added


def test_add_to_queue_keeps_the_classic_json_and_comfy_save(lora_tab_fns, queued):
    """A queued run gets the same hooks as Start training: the classic .json
    when it starts, Save in ComfyUI format when it ends well."""
    fns, names, defaults, cfg, path, _ = lora_tab_fns
    form, arch, base = _open(fns, names, defaults, path)
    form[names.index("convert_lora_to_comfy")] = True
    fns["do_add_to_queue"](arch, *form, True, base)
    (run,) = queued
    assert callable(run.on_finish)
    run.on_start(run)
    (saved,) = (path.parent / "out").glob("robin_*.json")
    assert _load(saved) == {**cfg, "convert_lora_to_comfy": True}

    queued.clear()
    form[names.index("convert_lora_to_comfy")] = False
    fns["do_add_to_queue"](arch, *form, False, base)
    (run,) = queued
    assert run.on_start is None and run.on_finish is None


def test_add_to_queue_refuses_what_start_refuses(lora_tab_fns, queued):
    fns, names, defaults, cfg, path, _ = lora_tab_fns
    form, arch, base = _open(fns, names, defaults, path)
    form[names.index("compile")] = True
    form[names.index("torch_compile")] = True
    fns["do_add_to_queue"](arch, *form, True, base)
    assert queued == []


def test_the_queue_runs_the_hooks(tmp_path):
    """on_start before the run, on_finish after a good one only."""
    import sys

    from kohya_gui_v2.run_preparation import PreparedRun
    from kohya_gui_v2.training_queue import QueueState, TrainingQueue

    calls = []

    def child(name, code):
        return PreparedRun(
            name=name,
            training_type="lora",
            output_dir=str(tmp_path / name),
            config_dir=str(tmp_path),
            run_config={},
            launcher_args=(sys.executable, "-c", code),
            extra_args=(),
            on_start=lambda run: calls.append(("start", run.name)),
            on_finish=lambda: calls.append(("finish", name)),
        )

    queue = TrainingQueue()
    queue.add(child("good", "pass"))
    queue.add(child("bad", "import sys; sys.exit(3)"))
    queue.start()
    deadline = time.monotonic() + 60
    while queue.snapshot().state is not QueueState.OFF:
        assert time.monotonic() < deadline
        time.sleep(0.05)
    assert calls == [("start", "good"), ("finish", "good"), ("start", "bad")]
