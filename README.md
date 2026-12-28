# Kohya's GUI

[![GitHub stars](https://img.shields.io/github/stars/bmaltais/kohya_ss?style=social)](https://github.com/bmaltais/kohya_ss/stargazers)
[![GitHub forks](https://img.shields.io/github/forks/bmaltais/kohya_ss?style=social)](https://github.com/bmaltais/kohya_ss/network/members)
[![License](https://img.shields.io/github/license/bmaltais/kohya_ss)](LICENSE.md)
[![GitHub issues](https://img.shields.io/github/issues/bmaltais/kohya_ss)](https://github.com/bmaltais/kohya_ss/issues)
[![Greptile: The War on Bugs](https://www.greptile.com/badge.svg)](https://www.greptile.com/?utm_source=oss_badge&utm_medium=readme&utm_campaign=greptile_for_open_source)

> **This is a community build of [bmaltais/kohya_ss](https://github.com/bmaltais/kohya_ss)**, based on v28.2.0. It
> follows the original and adds quality-of-life improvements and minor bug fixes, mainly for Windows.
> See [About this build](#about-this-build) for the differences and how to install it.

This is a GUI and CLI for training diffusion models.

This project provides a user-friendly Gradio-based Graphical User Interface (GUI) for [Kohya's Stable Diffusion training scripts](https://github.com/kohya-ss/sd-scripts). 
Stable Diffusion training empowers users to customize image generation models by fine-tuning existing models, creating unique artistic styles, 
and training specialized models like LoRA (Low-Rank Adaptation).

Key features of this GUI include:
*   Easy-to-use interface for setting a wide range of training parameters.
*   Automatic generation of the command-line interface (CLI) commands required to run the training scripts.
*   Support for LoRA, LoHa, LoKr, Dreambooth, fine-tuning, and Textual Inversion training.
*   Support for a wide range of base models: Stable Diffusion 1.5/2.x, SDXL, SD3, Flux.1, Lumina Image 2.0, Anima, HunyuanImage-2.1, and MOSS-Image (LoRA).
*   LECO (concept erasure/editing) training.

Windows and Linux (NVIDIA CUDA, AMD ROCm, Intel Arc) are supported, as is Linux ARM64 with an NVIDIA GPU (DGX Spark). macOS on Apple Silicon is available too, but compatibility may vary. Everything installs and runs through [`uv`](https://astral.sh/uv).

## About this build

This build has the features of the original v28.2.0 and uses the same sd-scripts version (v0.13.1). The training
features and supported models come from the original and from sd-scripts. What this build adds is mostly
quality-of-life improvements and minor bug fixes, listed under [What's different](#whats-different).

**Two GUIs.** `gui-uv.bat` / `./gui-uv.sh` open the **classic GUI**, the default in this build. `gui-uv-v2.bat` (or
`gui-uv.bat --v2`) opens **GUI v2**, the default in the original.

**torch and xformers.** This build stays on **torch 2.7.0 + xformers 0.0.30**, while bmaltais v28 moved to torch
2.11.0 + xformers 0.0.35. On Windows only xformers 0.0.30 brings its own FlashAttention-2: 0.0.35 looks for it in
torch or in the `flash-attn` package, and neither has it on Windows, so attention falls back to a kernel about 6x
slower (an Anima LoRA step went from 1.3 s to 1.9 s on an RTX 3090). On Linux, torch includes FlashAttention, so the
newer pair is fine there. To use the newer pair anyway, set these pins in the `cuda` group of `pyproject.toml`, then
run `uv lock` and `uv sync`:

```
"torch==2.11.0; sys_platform != 'darwin'",
"torchvision==0.26.0; sys_platform != 'darwin'",
"xformers==0.0.35; sys_platform != 'darwin' and platform_machine != 'aarch64'",
```

To check which attention xformers uses, run
`uv run python -c "import torch, xformers.ops.fmha as f; q=torch.randn(1,256,8,64,device='cuda',dtype=torch.bfloat16); print(f._dispatch_fw(f.Inputs(q,q,q), False).NAME)"`:
`fa2F@...` is FlashAttention-2, `cutlassF-pt` is the slow fallback.

The trade-off: torch 2.7.0 lacks security fixes that newer versions have, including one for loading untrusted
`.ckpt` / `.pth` files. Prefer `.safetensors` files, or use the newer pair.

### What's different

Compared with the original v28.2.0.

**Quality of life**
- **One config for both GUIs:** with *Also save a classic GUI .json* (GUI v2's LoRA tab, *Configuration File*, on by
  default), Save writes `<name>.toml` and `<name>.json`, and each Start or queued run saves
  `<output name>_<date>.json`. Settings that only one GUI has are kept.
- **Save in ComfyUI format** (Anima and HunyuanImage-2.1 LoRAs): converts every saved LoRA after training, keeping
  the file names. The original has a separate conversion tool, which is here too.
- **Run control** in both GUIs, with live status and *Sample now*, *Save now*, *Save state*, *Pause*, *Resume* and
  *Save & stop* buttons on the classic GUI's LoRA tab.
- **Sd-scripts 0.13 options in the classic GUI:** Gradient Checkpointing Skip Blocks and Replica Devices. The
  original has them in GUI v2 only.
- **Training console:** colours, one-line progress bars, and a timestamp on every log line.
- **"Training failed" window** that does not block the Start and Stop buttons, and closes at the next start.
- **Checks before a run starts** in GUI v2 for settings that cannot work together (MOSS-Image, Anima, Replica
  Devices).
- **LoRA post-hoc EMA (folder):** picks the checkpoints by folder, name filter and count, with a preview.
- **BLIP captioning** stays available: it runs on transformers 5 with `Salesforce/blip-image-captioning-large`.
- **MOSS-Image in the classic GUI** too (details below).

**Fixes**
- Anima LoRA in GUI v2: the xformers box is used. It was overridden by the torch attention mode.
- Opening a classic config with Multires noise in GUI v2 no longer sets Adaptive noise scale to -1, which stopped the
  run.
- Classic MOSS-Image configs open in GUI v2 as MOSS-Image, with their text encoder and VAE.
- *Open* in GUI v2 shows the file picker every time.
- Opening a config resets the settings the file does not have, in both GUIs. They used to keep the previous values.
- Package records left half-removed by old uv versions are cleaned up at startup. They made training fail.

### MOSS-Image

[MOSS-Image](https://github.com/OpenMOSS/MOSS-Image) (OpenMOSS) is a 5B single-stream DiT that uses
**Qwen3.5-9B** as its text encoder and the **FLUX.2 VAE**. Its LoRAs load in ComfyUI without conversion.

The original supports MOSS-Image LoRA training in GUI v2 since v28.2.0, and this build uses that version there (pick
*moss_image* as the architecture). This build also has it in the classic GUI.

**How to train one in the classic GUI:**
1. **LoRA tab → Model:** set *Pretrained model* to the MOSS-Image DiT: either the first shard
   `diffusion_pytorch_model-00001-of-00003.safetensors` from
   [OpenMOSS-Team/MOSS-Image-Base](https://huggingface.co/OpenMOSS-Team/MOSS-Image-Base), or a ComfyUI single file
   such as `moss_image_base_bf16.safetensors` / `moss_image_base_int8_convrot.safetensors`.
2. Tick the **MOSS-Image** checkbox, and set **LoRA type** to **MOSS-Image** (`networks.lora_generic`).
   Kohya LoHa / LoKr also work.
3. In the **MOSS-Image** panel, set the **Qwen3.5-9B text encoder** (`model-00001-of-00004.safetensors`, or the
   ComfyUI `qwen3.5_9b_int8_convrot.safetensors`) and the **FLUX.2 VAE** (`flux2-vae.safetensors`).
4. Use **bf16** mixed precision and gradient checkpointing, and keep **Cache Text Encoder Outputs** on.
   Turn **Shuffle caption** off: it can't be combined with cached text encoder outputs (the GUI tells you).

**Included options:**
- Timestep sampling preset that reproduces MOSS-Image's pre-training schedule (`truncated_logit_normal`).
- **ConvRot INT8** for the DiT and/or the text encoder (roughly halves weight VRAM; replaces fp8). Pre-quantized
  ComfyUI `*_int8_convrot` files are detected automatically.
- Block swap (up to 40 blocks) with the faster **H2D-only** mode, Unsloth activation offloading, and `torch.compile`.
- Multi-line captions, text-embedder LoRA, and cached text encoder outputs.
- The tokenizer (~20 MB) is downloaded once, then reused from the local cache.

**Rough VRAM guide** (from the [sd-scripts documentation](https://github.com/kohya-ss/sd-scripts/blob/main/docs/moss_image_train_network.md),
1024px, batch 1):

| GPU   | Suggested setup |
|-------|-----------------|
| 24 GB | bf16 DiT, text encoder outputs cached (INT8 text encoder if loading runs out of memory) |
| 16 GB | ConvRot INT8 for both the DiT and the text encoder |
| 12 GB | ConvRot INT8 for both + Blocks to swap 20–36 (needs ~15 GB system RAM) |

> **Tip (Windows):** install [`triton-windows`](https://github.com/woct0rdho/triton-windows) matching your PyTorch
> version for fast INT8 kernels. Without it, INT8 still saves memory but runs slower.

### Install this build

Requirements are the same as the original: [uv](https://astral.sh/uv) (it installs Python 3.11 itself), Git, and an NVIDIA GPU with a recent driver.
Always clone with `--recursive` so the matching sd-scripts version is downloaded too.

**Windows**

```powershell
git clone --recursive https://github.com/benfy95/kohya_ss.git
cd kohya_ss
.\gui-uv.bat
```

**Linux**

```bash
git clone --recursive https://github.com/benfy95/kohya_ss.git
cd kohya_ss
./gui-uv.sh
```

The detailed guides under [Installation Options](#installation-options) apply unchanged. Just use this repository's
URL in the `git clone` step.

**Updating an existing install of this build**

```bash
git pull
git submodule update --init --recursive
```

Then start it again with `gui-uv.bat` or `./gui-uv.sh`, which syncs the dependencies.

> **Update uv first** (`uv self update`, or `winget upgrade astral-sh.uv` if you installed it with winget). Old uv
> versions (seen with 0.7.21) leave half-removed package records behind when upgrading, which made training fail
> with `TypeError: expected string or bytes-like object, got 'NoneType'` (Python reports no version for
> `transformers`). The GUI now removes these leftovers automatically at startup and prints what it removed.

### Contributors

- **[benfy95](https://github.com/benfy95)**: maintainer of this build, testing
- **Claude (Anthropic), via Claude Code**: implementation of the improvements and fixes

All credit for the GUI goes to [bmaltais](https://github.com/bmaltais/kohya_ss) and its contributors, and for the
training scripts to [kohya-ss](https://github.com/kohya-ss/sd-scripts).

## Table of Contents

- [About this build](#about-this-build)
  - [What's different](#whats-different)
  - [MOSS-Image](#moss-image)
  - [Install this build](#install-this-build)
  - [Contributors](#contributors)
- [Installation Options](#installation-options)
  - [Local Installation Overview](#local-installation-overview)
  - [GPU requirements](#gpu-requirements)
  - [Cloud Installation Overview](#cloud-installation-overview)
    - [Colab](#-colab)
    - [Runpod, Novita, Docker](#runpod-novita-docker)
  - [Offline / air-gapped GUI shell](#offline--air-gapped-gui-shell)
- [Custom Path Defaults](#custom-path-defaults-with-configtoml)
- [Server Options](#server-options)
  - [`allowed_paths`](#allowed_paths)
  - [Remote / SSH: use `--headless`](#remote--ssh-use---headless)
  - [Security: set a username and password](#security-set-a-username-and-password)
- [LoRA](#lora)
  - [Sample image generation during training](#sample-image-generation-during-training)
  - [Troubleshooting](#troubleshooting)
  - [Page File Limit](#page-file-limit)
  - [No module called tkinter](#no-module-called-tkinter)
- [SDXL training](#sdxl-training)
- [Masked loss](#masked-loss)
- [Guides](#guides)
  - [Using Accelerate Lora Tab to Select GPU ID](#using-accelerate-lora-tab-to-select-gpu-id)
    - [Starting Accelerate in GUI](#starting-accelerate-in-gui)
    - [Running Multiple Instances (linux)](#running-multiple-instances-linux)
    - [Monitoring Processes](#monitoring-processes)
- [Interesting Forks](#interesting-forks)
- [Contributing](#contributing)
- [License](#license)
- [Change History](#change-history)
  - [Upcoming release (dev)](#upcoming-release-dev)
  - [v28.2.0](#v2820)
  - [v28.1.0](#v2810)
  - [v28.0.0](#v2800)
  - [v27.1.0](#v2710)
  - [v27.0.0](#v2700)
  - [v26.0.0](#v2600)


## Installation Options

You can run `kohya_ss` either **locally on your machine** or via **cloud-based solutions** like Colab or Runpod.

- If you have a GPU-equipped PC and want full control: install it locally with `uv`.
- If your system doesn’t meet requirements or you prefer a browser-based setup: use Colab or a paid GPU provider like Runpod or Novita.
- If you are a developer or DevOps user, Docker is also supported.

---

### Local Installation Overview

`kohya_ss` installs and runs with [`uv`](https://astral.sh/uv). You need [Git](https://git-scm.com/downloads) and a supported GPU. You do not need to install Python or PyTorch: `uv` downloads Python 3.11 and the right PyTorch build. The launch script offers to install `uv` on the first run.

Clone the repository with its submodule, then start the GUI.

Windows:

```cmd
git clone --recursive https://github.com/bmaltais/kohya_ss.git
cd kohya_ss
gui-uv.bat
```

Linux and macOS:

```bash
git clone --recursive https://github.com/bmaltais/kohya_ss.git
cd kohya_ss
./gui-uv.sh
```

The first run creates `.venv` and installs everything from `uv.lock`. Later runs update it automatically. To upgrade, run `git pull`, then `git submodule update --init --recursive`, then the launch script again.

Pick the launch command for your hardware:

| Platform                          | Launch command           | Instructions                                                                         |
|-----------------------------------|--------------------------|--------------------------------------------------------------------------------------|
| Windows (NVIDIA)                  | `gui-uv.bat`             | [uv_windows.md](./docs/Installation/uv_windows.md)                                   |
| Linux x86_64 (NVIDIA)             | `./gui-uv.sh`            | [uv_linux.md](./docs/Installation/uv_linux.md)                                       |
| Linux x86_64 (AMD ROCm)           | `./gui-uv.sh --use-rocm` | [uv_linux.md](./docs/Installation/uv_linux.md#amd-rocm-and-intel-arc)                |
| Linux x86_64 (Intel Arc)          | `./gui-uv.sh --use-ipex` | [uv_linux.md](./docs/Installation/uv_linux.md#amd-rocm-and-intel-arc)                |
| Linux aarch64 (NVIDIA, DGX Spark) | `./gui-uv.sh`            | [uv_linux.md](./docs/Installation/uv_linux.md#linux-arm64-nvidia-dgx-spark--gb10)    |
| macOS (Apple Silicon)             | `./gui-uv.sh`            | [uv_macos.md](./docs/Installation/uv_macos.md)                                       |

Pass `--use-rocm` or `--use-ipex` on every launch. Intel Macs and Linux ARM64 without an NVIDIA GPU are not supported.

### GPU requirements

| GPU                                   | Requirement                                                                                                            | PyTorch          |
|---------------------------------------|------------------------------------------------------------------------------------------------------------------------|------------------|
| NVIDIA (Windows, Linux x86_64, ARM64) | Driver R570 or newer (CUDA 12.8) and a Turing generation GPU or newer: RTX 20xx, GTX 16xx and later, Blackwell included | 2.11.0, cu128    |
| AMD (Linux x86_64)                    | ROCm 7.2 installed on the host                                                                                         | 2.14.1, ROCm 7.2 |
| Intel Arc (Linux x86_64)              | Intel GPU drivers and the oneAPI runtime                                                                               | 2.14.1, XPU      |
| Apple Silicon                         | An M-series Mac (MPS backend). NVIDIA-only features, such as 8-bit optimizers and `xformers`, are not available         | 2.14.1           |

Volta (Tesla V100, Titan V) and Pascal (GTX 10xx) GPUs are not supported. On Linux ARM64 there is no `xformers`, so training uses PyTorch's built-in attention.

### Cloud Installation Overview

#### 🦒 Colab

For browser-based training without local setup, use this Colab notebook:  
<https://github.com/camenduru/kohya_ss-colab>

- No installation required
- Free to use (GPU availability may vary)
- Maintained by **camenduru**, not the original author, so it may lag behind this release
- The free T4 GPU is a Turing card, which meets the [GPU requirements](#gpu-requirements)

| Colab                                                                                                                                                                          | Info               |
| ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------ |
| [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/camenduru/kohya_ss-colab/blob/main/kohya_ss_colab.ipynb) | kohya_ss_gui_colab |

> 💡 If you encounter issues, please report them on camenduru’s repo.

**Special thanks**  
I would like to express my gratitude to camenduru for their valuable contribution.

#### Runpod, Novita, Docker

These options are for users running training on hosted GPU infrastructure or containers.

- **[Runpod setup](docs/installation_runpod.md)** – Ready-made GPU background training via templates. Pick a pod with an NVIDIA driver R570 or newer.
- **[Novita setup](docs/installation_novita.md)** – Similar to Runpod, but integrated into the Novita UI.
- **[Docker setup](docs/installation_docker.md)** – For developers/sysadmins using containerized environments. NVIDIA GPUs only, with a driver R570 or newer.

### Offline / air-gapped GUI shell

After a normal install, the **local Gradio UI shell** is intended to run without the browser (or server process) fetching third-party CDN hosts for core assets:

| Layer | Offline after install? | Notes |
|-------|------------------------|--------|
| GUI shell (HTML/JS/CSS, theme fonts, About tab) | Yes | No Google Fonts, cdnjs iframe-resizer, About remote badges, or Gradio analytics by default |
| Install (PyPI / torch wheels / `uv` sync) | No | One-time network (or a pre-populated cache / mirror) is still required |
| Captioning / HF models / W&B / HF upload | Feature-dependent | Needs local model caches or intentional network; for hard offline training set `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` |

The public GitHub `README.md` may still use marketing badges; the **in-app About → README** view strips remote images so the browser does not load them.


## Custom Path Defaults with `config.toml`

`config.toml` holds your own default values. The GUI reads it at start and fills in the fields, so you do not have to pick the same folders each time.

1. Copy `config example.toml` in the `kohya_ss` folder and name the copy `config.toml`.
2. Open it in a text editor and change the values you want. Delete the lines you do not need: those fields keep the GUI's own default.
3. Restart the GUI.

Values belong to a section, such as `[folders]`. `config example.toml` lists the sections and keys. For example:

```toml
[model]
models_dir = "C:/ai/models"
train_data_dir = "C:/ai/datasets/my_lora/img"

[folders]
output_dir = "C:/ai/outputs"
reg_data_dir = "C:/ai/datasets/regularization"
logging_dir = "C:/ai/outputs/logs"

[basic]
learning_rate = 0.0001
```

Use forward slashes (`/`) in paths, on Windows too. A path is either absolute or relative to the `kohya_ss` folder.

**Using a Custom Config File Path:**

If you prefer to name your configuration file differently or store it in another location, you can specify its path using the `--config` command-line argument when launching the GUI:

*   On Windows: `gui-uv.bat --config D:/my_configs/kohya_settings.toml`
*   On Linux/macOS: `./gui-uv.sh --config /home/user/my_configs/kohya_settings.toml`

## Server Options

The `config.toml` file can also be used to configure the Gradio server.

### `allowed_paths`

The `allowed_paths` option allows you to specify a list of directories that the application can access. This is useful if you want to store your models, datasets, or other files on an external drive or in a location outside of the application's root directory.

**Example:**

```toml
[server]
allowed_paths = ["/mnt/external_drive/models", "/home/user/datasets"]
```

### Remote / SSH: use `--headless`

When you run the GUI on a remote machine (SSH, Runpod, Docker, cloud GPU) and open it in a browser, **start with `--headless`**.

Without it, native OS dialogs (easygui overwrite confirmation, local file pickers) run on the **server** process. Over SSH there is usually no interactive display, so those prompts can **block training indefinitely**.

`--headless` does two things that matter for remote use:

* Hides local file/folder picker buttons in the Gradio UI (type paths instead).
* Skips the easygui “overwrite existing model?” prompt and overwrites if the output name already exists.

Examples:

```bash
# Linux / macOS
./gui-uv.sh --listen 0.0.0.0 --server_port 7860 --headless

# Windows
gui-uv.bat --listen 0.0.0.0 --server_port 7860 --headless
```

If you start without `--headless` over SSH or without a display, the process logs a warning recommending `--headless`. There is no separate `--skip_overwrite` flag; use `--headless` for that behavior on train start.

### Security: set a username and password

> [!WARNING]
> `--listen` with a non-local address (such as `0.0.0.0`) or `--share` makes the GUI reachable from other machines. Without `--username` and `--password`, anyone who can reach it can run training and read or write files as the user that runs the GUI. The GUI logs a warning at startup when you do this.

Always set both options when you expose the GUI:

```bash
# Linux / macOS
./gui-uv.sh --listen 0.0.0.0 --headless --username <user> --password <password>

# Windows
gui-uv.bat --listen 0.0.0.0 --headless --username <user> --password <password>
```

The Hugging Face token and the Weights & Biases key are redacted from the logs, the printed training TOML, and saved GUI configs.

## LoRA

To train a LoRA, you can currently use the `train_network.py` code. You can create a LoRA network by using the all-in-one GUI.

Once you have created the LoRA network, you can generate images using auto1111 by installing [this extension](https://github.com/kohya-ss/sd-webui-additional-networks).

For more detailed information on LoRA training options and advanced configurations, please refer to our LoRA documentation:
- [LoRA Training Guide](docs/LoRA/top_level.md)
- [LoRA Training Options](docs/LoRA/options.md)

## Sample image generation during training

A prompt file might look like this, for example:

```txt
# prompt 1
masterpiece, best quality, (1girl), in white shirts, upper body, looking at viewer, simple background --n low quality, worst quality, bad anatomy, bad composition, poor, low effort --w 768 --h 768 --d 1 --l 7.5 --s 28

# prompt 2
masterpiece, best quality, 1boy, in business suit, standing at street, looking back --n (low quality, worst quality), bad anatomy, bad composition, poor, low effort --w 576 --h 832 --d 2 --l 5.5 --s 40
```

Lines beginning with `#` are comments. You can specify options for the generated image with options like `--n` after the prompt. The following options can be used:

- `--n`: Negative prompt up to the next option.
- `--w`: Specifies the width of the generated image.
- `--h`: Specifies the height of the generated image.
- `--d`: Specifies the seed of the generated image.
- `--l`: Specifies the CFG scale of the generated image.
- `--s`: Specifies the number of steps in the generation.

The prompt weighting such as `( )` and `[ ]` is working.

## Troubleshooting

If you encounter any issues, refer to the troubleshooting steps below.

### Page File Limit

If you encounter an X error related to the page file, you may need to increase the page file size limit in Windows.

### No module called tkinter

If you encounter an error indicating that the module `tkinter` is not found, delete the `.venv` folder and run `gui-uv.sh` / `gui-uv.bat` again.

## SDXL training

For detailed guidance on SDXL training, please refer to the [official sd-scripts documentation](https://github.com/kohya-ss/sd-scripts/blob/main/docs/train_SDXL-en.md) and relevant sections in our [LoRA Training Guide](docs/LoRA/top_level.md).

## Masked loss

The masked loss is supported in each training script. To enable the masked loss, specify the `--masked_loss` option.

> [!WARNING]
> The feature is not fully tested, so there may be bugs. If you find any issues, please open an Issue.

ControlNet dataset is used to specify the mask. The mask images should be the RGB images. The pixel value 255 in R channel is treated as the mask (the loss is calculated only for the pixels with the mask), and 0 is treated as the non-mask. The pixel values 0-255 are converted to 0-1 (i.e., the pixel value 128 is treated as the half weight of the loss). See details for the dataset specification in the [LLLite documentation](./docs/train_lllite_README.md#preparing-the-dataset).

## Guides

The following are guides extracted from issues discussions

### Using Accelerate Lora Tab to Select GPU ID

#### Starting Accelerate in GUI

- Open the kohya GUI on your desired port.
- Open the `Accelerate launch` tab
- Ensure the Multi-GPU checkbox is unchecked.
- Set GPU IDs to the desired GPU (like 1).

#### Running Multiple Instances (linux)

- For tracking multiple processes, use separate kohya GUI instances on different ports (e.g., 7860, 7861).
- Start instances using `nohup ./gui-uv.sh --listen 0.0.0.0 --server_port <port> --headless > log.log 2>&1 &`.

#### Monitoring Processes

- Open each GUI in a separate browser tab.
- For terminal access, use SSH and tools like `tmux` or `screen`.

For more details, visit the [GitHub issue](https://github.com/bmaltais/kohya_ss/issues/2577).

## Interesting Forks

To finetune HunyuanDiT models or create LoRAs, visit this [fork](https://github.com/Tencent/HunyuanDiT/tree/main/kohya_ss-hydit)

## Contributing

Contributions are welcome! If you'd like to contribute to this project, please consider the following:
- For bug reports or feature requests, please open an issue on the [GitHub Issues page](https://github.com/bmaltais/kohya_ss/issues).
- If you'd like to submit code changes, open a pull request against the `dev` branch, not `master`. `master` only moves at a release. See [CONTRIBUTING.md](CONTRIBUTING.md) for the checks to run.
- For security-related concerns, please refer to our [SECURITY.md](SECURITY.md) file.

## License

This project is licensed under the Apache License 2.0. See the [LICENSE.md](LICENSE.md) file for details.

## Change History

The upcoming release and the last published release are detailed here. For the full history of published releases, see [GitHub Releases](https://github.com/bmaltais/kohya_ss/releases).

### Upcoming release (dev)

This entry collects what is on the `dev` branch. The version number is set when the release is tagged. For the full list, see the pull requests merged into [`dev`](https://github.com/bmaltais/kohya_ss/pulls?q=is%3Apr+is%3Amerged+base%3Adev).

Nothing yet.

### v28.2.0

**New**
- **MOSS-Image LoRA training.** A new LoRA architecture in the new GUI, with the guide's settings applied when you pick it (1024 px, bf16, truncated logit-normal timesteps, cached text encoder outputs, gradient checkpointing, torch attention). Its own options have controls: text encoder, ConvRot INT8 (DiT and text encoder), text encoder block swap, max token length, skipped blocks in sample negatives (#3711).
- **Native OFTv2 and BOFT LoRA types** for SD1.5, SD2 and SDXL (sd-scripts' own `networks.oft_v2` and `networks.boft`, apart from the LyCORIS ones), with block size, block count, butterfly factor, COFT, shared block, conv and include/exclude patterns (#3710).
- **Convert LoRA format** (LoRA tools): Anima and HunyuanImage LoRAs to the layout ComfyUI loads and back, and FLUX LoRAs between the ai-toolkit and sd-scripts layouts. A file the converter would damage or only partly convert is refused (#3708).
- **LoRA post-hoc EMA** (LoRA tools): merge a series of saved checkpoints into one EMA-smoothed LoRA (beta, beta2 or sigma_rel) (#3709).
- **Resize LoRA**: SVD method `qr` (exact, much faster on large LoRAs). **Merge LoRA**: Concat and Shuffle. **Merge FLUX LoRA**: merge the text encoder LoRA into the clip_l and t5xxl files (#3706).
- **Additional parameters** on the LeCo and Anima LLLite tabs, like the other training tabs (#3707).
- **Inpainting training on Textual Inversion** (SD1/2, SDXL) (#3705).

**Fixed**
- **SageAttention is refused for training.** sd-scripts supports `sageattn` for inference only; training with it raised the loss without any warning. Both GUIs now refuse a training run that selects it, also when it is typed into Additional parameters. Presets that name it still open (#3720).
- **ROCm and Intel GPUs on Linux:** `gui-uv.sh --use-rocm` and `--use-ipex` no longer swap PyTorch back to the NVIDIA build when a training starts (#3719).
- The LoRA tab's **Network args** box was ignored: what you typed never reached the training. It now adds your key=value pairs after the ones the form builds, and yours win on a repeated key. A pair without `=` is refused before launch instead of crashing the trainer after the models load (#3713).
- **HunyuanImage LoRA** defaulted to xformers attention, which crashes at batch size above 1 when captions differ in length. It now defaults to torch attention (#3712).
- The `train_inpainting` checkbox showed on DreamBooth and Finetune for SD3, FLUX.1, Anima and Lumina, where sd-scripts ignores it. It is gone there (#3705).
- Ten newer Advanced options (block swap host-to-device, ring size, pinned memory, checkpointing skip blocks, replica devices and warmup, run control, timestep cutoff and uniform ratio, show timesteps offset) have proper labels and help (#3705).

**Behind the scenes**
- CI starts the real `gui-uv.bat` on Windows for both GUIs on every pull request (#3704).

### v28.1.0

See the [v28.1.0 release notes](https://github.com/bmaltais/kohya_ss/releases/tag/v28.1.0).

### v28.0.0

See the [v28.0.0 release notes](https://github.com/bmaltais/kohya_ss/releases/tag/v28.0.0).

### v27.1.0

See the [v27.1.0 release notes](https://github.com/bmaltais/kohya_ss/releases/tag/v27.1.0).

### v27.0.0

See the [v27.0.0 release notes](https://github.com/bmaltais/kohya_ss/releases/tag/v27.0.0).

### benfy95 build (2026-12-28)

**Changed**
- Merged bmaltais/kohya_ss v28.2.0 (see v28.2.0 above). It changes no torch, xformers or sd-scripts version, so
  this build stays on torch 2.7.0 + xformers 0.0.30.
- GUI v2's MOSS-Image is now upstream's, plus this build's classic config import, start checks, *Train text
  embedder* and *ConvRot INT8 backward*. The classic GUI's MOSS-Image is unchanged; upstream has none there.
- LoRA tools: upstream's *LoRA post-hoc EMA* (a list of files) sits next to this build's
  *LoRA post-hoc EMA (folder)* (pick by folder, name filter and count).
- SageAttention is refused for training on the classic MOSS-Image settings too: it is inference only.

### benfy95 build (2026-12-14)

**Changed**
- Merged bmaltais/kohya_ss v28.1.0 (training queue, Extra resolutions, Make sample images, Florence-2
  captioning, JPEG XL, Merge FLUX LoRA and Windows `\x` path fixes; see v28.1.0 above). It changes no torch,
  xformers or sd-scripts version, so this build stays on torch 2.7.0 + xformers 0.0.30.
- Queued runs (GUI v2 *Add to queue*) get this build's MOSS-Image, Anima and Replica checks, the classic GUI
  `.json` and *Save in ComfyUI format*, like *Start training*.
- The training console (colours, timestamps, a clean progress bar, an ANSI-free failure tail) also covers
  queued runs and Make sample images.
- BLIP (v1) captioning stays next to the new Florence-2 tab. Make sample images also accepts MOSS-Image LoRAs.
- Fixed: GUI v2's Open showed the file picker only the first time (with a file in the box it reopened that file),
  and opening a classic `.json` kept the previous config's value for every setting the file lacks. Open now
  always asks, Cancel leaves the form alone, and a setting the file lacks gets its default, as in the classic GUI.

### benfy95 build (2026-12-13)

**Changed**
- Merged bmaltais/kohya_ss up to v28.0.0 (new GUI v2, Python 3.11, security and training fixes).
- Stays on torch 2.7.0 + xformers 0.0.30 (upstream moved to torch 2.11 + xformers 0.0.35): the newer xformers has
  no FlashAttention on Windows, which made an Anima LoRA run about 45% slower (1.3 s -> 1.9 s per step, RTX 3090).
- The classic GUI stays the default; GUI v2 opens with `gui-uv-v2.bat` or `--v2`.
- GUI v2's LoRA tab trains MOSS-Image too (architecture *moss_image*); it opens classic MOSS-Image configs and
  the `[moss_image]` section of `config.toml`.
- GUI v2's LoRA tab: *Save in ComfyUI format* (Anima, HunyuanImage) and the classic GUI's MOSS-Image, Anima
  compile and Replica Devices checks before a run starts.
- GUI v2's LoRA tab saves a classic GUI `.json` too (on Save and on each Start), so one config works in both GUIs.
- Fixed: GUI v2 (upstream too) set Adaptive noise scale to -1 when opening a classic config with Multires noise,
  and sd-scripts then refused the run.
- Fixed: GUI v2 (upstream too) ignored the xformers box for Anima LoRAs (it always sent Attention mode "torch",
  which overrides it), so Anima LoRA training ran without FlashAttention and about 45% slower.
- Gradio 6.33.0.
- BLIP (v1) captioning stays available: it runs on transformers 5 via `tools/blip_caption.py` (upstream hid the
  tab). LyCORIS/iA3 is no longer offered (it always failed: the installed LyCORIS has no iA3).

**Fixed**
- Start / Stop training buttons stuck or missing after a failed training.
- Pressing *Start training* closes a "Training failed" window left open; that window now opens in front.

### benfy95 build (2026-11-25)

**Changed**
- sd-scripts backend v0.12.3 → v0.13.1 (no dependency changes).

**Added**
- Run control for LoRA training (`--run_control`): status panel and Sample / Save / Save state / Pause / Resume /
  Save & stop buttons.
- Gradient Checkpointing Skip Blocks for Anima (LoRA, fine-tuning, LLLite) and MOSS-Image.
- Replica Devices (single-process multi-GPU LoRA) for Anima and MOSS-Image, with pre-launch checks.
- Text Encoder Blocks to Swap for MOSS-Image.
- LoRA → Tools → Post-Hoc EMA (`networks/lora_post_hoc_ema.py`).
- Resize LoRA: SVD method (`merged` / `qr`).

### benfy95 build (2026-11-17)

**Added**
- MOSS-Image LoRA training (sd-scripts `moss_image_train_network.py`, `networks.lora_generic`), including ConvRot
  INT8, H2D-only block swap and Kohya LoHa/LoKr support.
- "Save in ComfyUI format" option for Anima / HunyuanImage-2.1 LoRAs (converts every saved file in place after training).

**Changed**
- sd-scripts backend v0.11.1 → v0.12.3; `transformers` 5.17.0, `diffusers` 0.40.0, `huggingface-hub` 1.32.0,
  `safetensors` 0.8.0, `schedulefree` 1.4.1, `accelerate` ≥ 1.15.0.
- BLIP captioning now uses transformers' BLIP-large model (`tools/blip_caption.py`).

**Fixed**
- Training console output: colours, full-width one-line progress bars, timestamps on every line, visible
  checkpoint-save messages, and stop/end messages on their own line.
- Repeated Starlette `HTTP_422_UNPROCESSABLE_ENTITY` deprecation warning from Gradio is filtered.
- Updating an existing install with an old uv could leave half-removed `*.dist-info` folders that made
  `importlib.metadata` report no version for `transformers`, crashing training at `import diffusers`. The GUI
  removes these leftovers at startup.
- Loaded configs now stick: GUI handlers no longer write stale on-screen values back over a freshly loaded
  config. This reset Network Rank / Conv Rank (a config saved with rank 32 trained at 8), LR warmup, and
  v-parameterization whenever the loaded LoRA type or scheduler differed from the one on screen (e.g. right
  after starting the GUI). Verified by a load -> save round-trip with all 312 settings unchanged.

### v26.0.0

See the [v26.0.0 release notes](https://github.com/bmaltais/kohya_ss/releases/tag/v26.0.0).
