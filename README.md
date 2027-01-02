<h1>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/qjet-logo-dark.svg">
  <img alt="QJet" src="docs/images/qjet-logo-light.svg" width="560">
</picture>
</h1>

**Large models with their full context on one RTX 5090.** QJet is an inference engine for one NVIDIA RTX 5090 (32 GB)
and nothing else, written from scratch in C++ / CUDA with a small Python server in front. It serves OpenAI- and
Anthropic-compatible APIs, so coding agents such as Claude Code and Codex can use it as their backend. It runs on Linux,
WSL2 and Windows.

## Models

| Model | safetensors | GGUF | Context | Decode, one request (tok/s) | Prefill of a 152K-token prompt (tok/s; first token after) |
| --- | :---: | :---: | ---: | ---: | ---: |
| [Qwen3.8-27B](docs/models/qwen3.8-27b.md) | ✅ NVFP4 | ✅ | 262,144 | 452 / 660 / 259 (NVFP4)<br>341 / 559 / 224 (GGUF) | 6,771; 22.4 s (NVFP4)<br>3,184; 47.7 s (GGUF) |
| [Qwen4-35B-A3B](docs/models/qwen4-35b-a3b.md) | ✅ NVFP4 | ✅ | 262,144 (NVFP4)<br>223,232 (GGUF)<br>1,048,576 with host RAM | 887 / 1,129 / 621 (NVFP4)<br>772 / 978 / 545 (GGUF) | 33,967; 4.5 s (NVFP4)<br>24,268; 6.3 s (GGUF) |
| [Muse Glimmer 1.5 30B](docs/models/muse-glimmer-1.5-30b.md) | ✅ NVFP4 | ✅ | 1,048,576 | 357 / 614 / 255 (NVFP4)<br>318 / 498 / 190 (GGUF) | 8,055; 17.5 s (NVFP4)<br>3,196; 44.2 s (GGUF) |
| [NemoChonk Nano 95B A7B](docs/models/nemochonk-nano-95b-a7b.md) | ✅ MXFP4 | ✅ | 131,072<br>up to 1,048,576 | 281 / 296 / 264 (MXFP4) | 8,023; 8.6 s for 69K tokens |

Decode is for code / JSON / prose. Measured at a **400 W power limit** (the card's default is 575 W) through the server
with each model's defaults, on 2026-12-29 (v0.16.0); NemoChonk Nano and the GGUF files of Qwen3.8-27B and Muse Glimmer
earlier: [benchmarks](docs/benchmarks.md#all-models).

The formats are quantized checkpoints; unquantized (BF16) ones do not run. Which files and quantizations each model
takes: [Models](docs/models/README.md#weight-formats).

## What it does

- **The full context on a 32 GB card.** The engine plans the VRAM once at startup and gives everything it can to the KV
  cache: 602K tokens with Qwen3.8-27B, 2.7–6.1x what vLLM, SGLang and NInfer fit in the settings measured, with eight
  requests, images and speculative decoding enabled at once ([how](docs/models/qwen3.8-27b.md#long-context-on-a-32-gb-card)).
- **Speed.** Qwen4-35B-A3B decodes one request at 620 to 1,130 tok/s and prefills a 152K-token prompt at 34,000 tok/s (4.5 s). Qwen3.8-27B decodes one request 1.3–3.8x as fast as those engines and answers a 152K-token prompt in 22 s
  instead of 31–51 s ([comparison](docs/other-engines.md)).
- **Made for agents.** Up to 16 requests at once (Qwen4-35B-A3B 32, NemoChonk Nano 8), a prefix cache for growing conversations, tool
  calls, structured output, images, and videos (not with NemoChonk Nano), with the same API for every model.
- **Speculative decoding** with each model's own draft, which is downloaded with it.

It is not a general engine: the kernels, the memory plan and the scheduler are written for these models on this one GPU.

## Requirements

- An RTX 5090 (no other GPU) and a recent NVIDIA driver for CUDA 13.
- Linux or WSL2 with Docker and the NVIDIA Container Toolkit, or 64-bit Windows with the [Windows package](#windows-native).
- 16 GB of host RAM; 32 GB for Qwen4-35B-A3B with 1M tokens; about 28 GB free for NemoChonk Nano's release (13 GB for
  its GGUF `IQ3_XXS`).
- 19 to 64 GB of disk for a model's weights.

Details: [Installation](docs/installation.md#requirements).

## Quick start

First the configurator, then the server. The configurator is a page in the browser that asks which model to run, shows
the download size and how much context it leaves on your card, downloads the model and writes the settings.

### Linux and WSL2 (Docker)

```bash
git clone https://github.com/mkyt/qjet && cd qjet
scripts/configurator.sh                     # 1. choose a model, download it, press Start to save (Ctrl-C closes it)
scripts/serve.sh up                         # 2. serves it on 127.0.0.1:8000
docker compose logs -f serve                # wait for "engine ready"; the log shows the memory plan
```

The first command also downloads the serving image (60 MB). The models go into `./hf`; to keep them on another disk,
make it a symlink first.

### Windows (native)

Unzip `qjet-<version>-windows-x64.zip` from the [releases](https://github.com/mkyt/qjet/releases) and run
`qjet-tray.exe`. It opens the configurator at the first start, and starts the server when you are done there. It needs no WSL2,
Docker or administrator rights, and is as fast as under WSL2. More: [Windows (native)](docs/installation.md#windows-native).

### Try it

Open http://127.0.0.1:8000/chat, or send a request (the server answers with the model it runs, whatever the name):

```bash
curl -s http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model": "qjet", "messages": [{"role": "user", "content": "Hello!"}]}'
```

### Changing the model

Run the configurator again (Windows: **Models** or **Settings** in the tray menu). Several models can be downloaded; the
server runs one at a time and follows the configurator's changes while it is running. Each model comes with ready-made
profiles, its weights with the settings for them:

| Model | Profile | Weights | Download |
| --- | --- | --- | ---: |
| Qwen3.8-27B | `qwen3.8-27b-nvfp4` | safetensors NVFP4 (`gdnfp4`) | 23 GB |
| | `qwen3.8-27b-gguf` | GGUF `UD-Q4_K_XL` | 22.7 GB |
| Qwen4-35B-A3B | `qwen4-35b-nvfp4` | safetensors NVFP4 (RadixArk) | 38.7 GB |
| | `qwen4-35b-gguf`, `qwen4-35b-gguf-1m` | GGUF `UD-Q4_K_XL` | 37.9 GB |
| Muse Glimmer 1.5 30B | `muse-glimmer-30b-nvfp4` | safetensors NVFP4 | 19.3 GB |
| | `muse-glimmer-30b-gguf` | GGUF `UD-Q4_K_XL` | 21.4 GB |
| NemoChonk Nano 95B A7B | `nemochonk-nano-mxfp4` | safetensors MXFP4 | 64 GB |
| | `nemochonk-nano-gguf` | GGUF `IQ3_XXS` | 41.5 GB |

The configurator also finds other quantizations and fine-tunes on Hugging Face and checks whether they run before it
downloads them. Everything works [from the command line](docs/models/README.md#from-the-command-line) too.

## Using it

- **Clients.** OpenAI-compatible: `http://127.0.0.1:8000/v1`, any API key. Claude Code:
  `ANTHROPIC_BASE_URL=http://127.0.0.1:8000`. Codex: the same `/v1` with `wire_api = "responses"`
  ([API and clients](docs/api.md)).
- **In the browser.** `/ui` shows the speed and the VRAM, and tries other settings or another model until the server
  restarts; `/chat` is a simple chat page.
- **Settings.** The configurator (`scripts/configurator.sh`; Windows: **Settings** in the tray menu) writes them into
  `config/qjet.toml` (Windows: `qjet.toml` next to the program), and the running server applies them
  ([Configuration](docs/configuration.md)). The server accepts connections from this PC only until you
  [open it](docs/configuration.md#using-it-from-other-machines).

## Updating

Docker: `git pull`, then `scripts/serve.sh update`. Windows package: `update.cmd`. The weights and settings stay
([Updating](docs/installation.md#updating)).

## Documentation

| Page | What is in it |
| --- | --- |
| [Models](docs/models/README.md) | The models side by side, safetensors and GGUF support, downloads |
| [Qwen3.8-27B](docs/models/qwen3.8-27b.md) · [Qwen4-35B-A3B](docs/models/qwen4-35b-a3b.md) · [Muse Glimmer 1.5 30B](docs/models/muse-glimmer-1.5-30b.md) · [NemoChonk Nano 95B A7B](docs/models/nemochonk-nano-95b-a7b.md) | Each model's specification, weights, settings, benchmarks and quality |
| [Benchmarks](docs/benchmarks.md) | All models on the same tests, the conditions, power limit and energy, weak spots |
| [Other engines](docs/other-engines.md) | Qwen3.8-27B against vLLM, SGLang and NInfer |
| [Installation and updating](docs/installation.md) | Requirements, Docker, updates, the Windows package |
| [API and clients](docs/api.md) | Endpoints, images and videos, sampling, structured output, tools |
| [Configuration](docs/configuration.md) | Every setting, profiles, the stats page, the configurator |
| [Architecture](docs/architecture.md) · [Decisions](docs/decisions.md) | How the engine works, and the measured reasons behind each choice |
| [Development](docs/development.md) | Correctness checks, tests, repository layout |

## License

MIT ([LICENSE](LICENSE)). The model weights are downloaded from their publishers, not distributed here, and carry their own
licenses (Qwen3.8-27B, NVIDIA's NVFP4 checkpoint of it, its drafts and the gdnfp4 build: Apache-2.0). The Windows package also contains Python and its
packages under their own licenses (in the package). The golden prompt texts are public domain or from this repository
([bench/golden/sources/README.md](bench/golden/sources/README.md)).
