"""benfy95 build: save the v2 LoRA form as a classic GUI config (.json).

The reverse of `legacy_import.import_legacy`, so one config file works in both
GUIs. It starts from the classic config the form was opened from (`base`) and
writes only the settings that differ from what v2 read out of it: a classic
setting v2 has no field for (Noise offset type, the model list, another
architecture's section...) or does not use for this architecture stays as it
was. Without a base (a v2 .toml, a fresh form) every setting is written.

A v2 setting the classic GUI has no field for is kept under its own name: the
classic GUI ignores it, and v2 reads it back.

`tests/test_v2_classic_export.py` round-trips every LoRA preset through
import and export.
"""

import functools
import glob
import inspect
import json
import os

from kohya_gui import lora_gui
from kohya_gui.redaction import is_secret_key, saved_value

from .fields import Widget
from .legacy_import import ARCH_PARAM_PREFIXES, RENAME_MAPS, import_legacy
from .tabs.lora_fields import LORA_REGISTRY

_PRESETS = os.path.join(os.path.dirname(os.path.dirname(__file__)), "presets", "lora")

# The classic model checkbox of each architecture (sd15 / sd2: none ticked).
ARCH_CHECKBOXES = {
    "sdxl": "sdxl",
    "sd3": "sd3_checkbox",
    "flux1": "flux1_checkbox",
    "hunyuan_image": "hunyuan_image_checkbox",
    "anima": "anima_checkbox",
    "lumina": "lumina_checkbox",
    "moss_image": "moss_image_checkbox",
}

# v2 fields the classic GUI works out when a run starts (from the LoRA type,
# the learning rates, the architecture...): never a setting of their own.
_DERIVED = frozenset(
    {
        "architecture",
        "training_type",
        "network_args",
        "network_module",
        "network_train_unet_only",
        "network_train_text_encoder_only",
        # v2's Resume from Hugging Face box; the classic setting of that name
        # is the text v2 splits into `resume` and this box.
        "resume_from_huggingface",
    }
)
# Written by `_composites` (a classic setting made of several v2 fields).
_COMPOSED = frozenset(
    {"xformers", "sdpa", "max_train_epochs", "max_train_steps", "lr_warmup_steps"}
)
_NOISE = (
    "noise_offset",
    "noise_offset_random_strength",
    "adaptive_noise_scale",
    "multires_noise_iterations",
    "multires_noise_discount",
)


@functools.cache
def classic_params() -> tuple:
    """The settings a classic LoRA config holds (`save_configuration`'s)."""
    names = inspect.signature(lora_gui.save_configuration).parameters
    return tuple(n for n in names if n not in ("save_as_bool", "file_path"))


@functools.cache
def _reference_values() -> dict:
    """A value of each classic setting as the classic GUI saves it (its type),
    from the shipped LoRA presets."""
    ref = {}
    for path in sorted(
        glob.glob(os.path.join(_PRESETS, "**", "*.json"), recursive=True)
    ):
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, ValueError):
            continue
        for key, value in data.items():
            if value is not None:
                ref.setdefault(key, value)
    return ref


def classic_key(name: str, arch_key: str) -> str | None:
    """The classic setting v2 field `name` comes from on `arch_key` (the
    architecture's own `<prefix>_<name>` first, as the importer reads it)."""
    params = set(classic_params())
    fields = set(LORA_REGISTRY.names())
    for prefix in ARCH_PARAM_PREFIXES.get(arch_key, ()):
        key = prefix + name
        if key in params and key not in fields:
            return key
    key = {v: k for k, v in RENAME_MAPS["lora"].items()}.get(name, name)
    return key if key in params else None


def _to_classic(value, reference):
    """`value` in the type the classic GUI saves the setting in."""
    if value is None or reference is None or isinstance(value, type(reference)):
        return value
    if value == "" and isinstance(reference, (int, float)):
        # An empty v2 box of a classic number: v1's 0 (a text_encoder_lr of
        # 0 trains the U-Net / DiT only).
        return 0
    try:
        if isinstance(reference, bool):
            return bool(value)
        if isinstance(reference, int):
            number = float(value or 0)
            return int(number) if number == int(number) else number
        if isinstance(reference, float):
            return float(value or 0)
        # A number stays a number: some old presets hold numbers as text.
    except (TypeError, ValueError):
        pass
    return value


def _same(spec, a, b) -> bool:
    a, b = spec.normalize_widget_value(a), spec.normalize_widget_value(b)
    if a == b:
        return True
    try:
        return float(a or 0) == float(b or 0)
    except (TypeError, ValueError):
        return (a in (None, "")) and (b in (None, ""))


def _number(value) -> float:
    try:
        return float(value or 0)
    except (TypeError, ValueError):
        return 0.0


def classic_config(values: dict, arch_key: str, base: dict | None = None) -> dict:
    """The classic config of the v2 form `values` (raw widget values) on
    `arch_key`, built on `base` (the classic config it was opened from)."""
    base = dict(base or {})
    result = import_legacy(base, "lora", arch_key) if base else None

    def changed(name: str) -> bool:
        """Edited in v2: different from what v2 read out of `base`, or for a
        setting `base` does not hold, from the field's default."""
        if result is None:
            return True
        spec = LORA_REGISTRY[name]
        was = result.values.get(name) if name in result.supplied_keys else spec.default
        return not _same(spec, values.get(name), was)

    ref = {**_reference_values(), **base}
    out = dict(base)
    for spec in LORA_REGISTRY:
        name = spec.name
        if name in _DERIVED or name in _COMPOSED or name not in values:
            continue
        if not changed(name):
            continue
        value = values[name]
        key = classic_key(name, arch_key)
        if key is None:
            # A v2-only setting, under its own name (the classic GUI ignores it).
            if _same(spec, value, spec.default):
                out.pop(name, None)
            else:
                out[name] = value
            continue
        if value is None and spec.widget is not Widget.CHECKBOX:
            continue
        value = _to_classic(value, ref.get(key))
        if value is not None or spec.widget is Widget.CHECKBOX:
            out[key] = value
    out.update(_composites(values, arch_key, changed, out))
    return {
        k: saved_value(k, v)
        for k, v in sorted(out.items())
        if not is_secret_key(k) and k not in ("file_path", "save_as", "headless")
    }


def _composites(values: dict, arch_key: str, changed, out: dict) -> dict:
    """The classic settings made of several v2 fields."""
    # Only the boxes whose state is wrong for `arch_key` (a classic config
    # from before a model was added has no box for it).
    new = {
        box: arch == arch_key
        for arch, box in ARCH_CHECKBOXES.items()
        if bool(out.get(box)) != (arch == arch_key)
    }
    if changed("xformers") or changed("sdpa"):
        new["xformers"] = (
            "xformers"
            if values.get("xformers")
            else "sdpa" if values.get("sdpa") else "none"
        )
    if changed("max_train_epochs") or changed("max_train_steps"):
        # The classic GUI's Epoch: sent as max_train_epochs when steps and Max
        # train epoch are both 0 (common_gui.resolve_max_train_epochs).
        epochs = int(_number(values.get("max_train_epochs")))
        steps = int(_number(values.get("max_train_steps")))
        if epochs:
            new["epoch"] = epochs
        new["max_train_epochs"] = epochs if steps else 0
        new["max_train_steps"] = steps
    if changed("lr_warmup_steps"):
        # v2 holds one value: steps, or below 1 a ratio of the run (the
        # classic percent / 100, common_gui.resolve_lr_warmup_steps).
        warmup = _number(values.get("lr_warmup_steps"))
        if 0 < warmup < 1:
            new["lr_warmup"] = round(warmup * 100, 6)
            new["lr_warmup_steps"] = 0
        else:
            new["lr_warmup"] = 0
            new["lr_warmup_steps"] = int(warmup)
    if changed("wandb_run_name") and values.get("wandb_run_name") == values.get(
        "output_name"
    ):
        # v2 fills an empty W&B run name with the output name on Open; the
        # classic GUI does that itself when the field is empty.
        new["wandb_run_name"] = ""
    if any(changed(name) for name in _NOISE):
        # The classic GUI sends one kind of noise offset: Multires when its
        # iterations are set, else Original.
        multires = _number(values.get("multires_noise_iterations")) > 0
        new["noise_offset_type"] = "Multires" if multires else "Original"
    return new


def write_classic_config(path: str, config: dict) -> None:
    """Write `config` as the classic GUI does (sorted, indented JSON)."""
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)


def classic_base_for(path: str) -> dict | None:
    """The classic config a v2 form opened from `path` builds on: the file
    itself for a .json, the .json of the same name next to a .toml."""
    stem, ext = os.path.splitext(path or "")
    json_path = path if ext.lower() == ".json" else f"{stem}.json"
    if not os.path.isfile(json_path):
        return None
    try:
        with open(json_path, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None
