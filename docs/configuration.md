# Configuration

Settings are kept in a TOML file of global settings and profiles ([below](#settings-files-and-profiles)), or set as
environment variables of `frontend/server.py`, with the same names and defaults however it is started (the exceptions
are in the first table of [How settings work](#how-settings-work), and `HOST`). The startup log prints the memory plan. Task IDs such as `P7-13` refer to
[decisions.md](decisions.md).

## Settings files and profiles

The settings can live in one TOML file, the same for Docker and the Windows package: **global settings** (the server
and the machine) and **profiles**, each a model with its memory, scheduling and the defaults of a request's options.
QJet ships a profile for each model it serves; yours are files of the same form next to the settings file, and a
profile is shared as its file ([Sharing a profile](#sharing-a-profile)).

| Profile (`frontend/profiles/`) | What it serves |
| --- | --- |
| `qwen3.8-27b` | Qwen3.8-27B NVFP4 (`gdnfp4`), DSpine, 262K context, 8 requests at once (the built-in defaults) |
| `qwen3.8-27b-gguf` | Qwen3.8-27B from unsloth's GGUF `UD-Q4_K_XL` ([GGUF files](#gguf-files)) |
| `qwen4-35b` | Qwen4-35B-A3B from unsloth's GGUF `UD-Q4_K_XL`, DFlash 2, 262K context, 4 requests at once ([Qwen4-35B-A3B](#qwen4-35b-a3b)) |
| `qwen4-35b-1m` | Qwen4-35B-A3B as `qwen4-35b`, with the 1,048,576-token context: 12 GiB of the KV and 3 GiB of experts in pinned host RAM |
| `muse-glimmer-30b` | Muse Glimmer 1.5 30B NVFP4 (`WEIGHTS=glimmer`, meta-models' checkpoint), FP8 KV (global layers), 1M context, 8 requests at once (batched steps), speculative decoding with its DFlash 2 drafter, images and video (vision tower in pinned host memory) |
| `nemochonk-nano` | NemoChonk Nano 95B A7B (`WEIGHTS=nemochonk`, Mistral's release), its MTP block, FP8 KV, 128K context, 8 requests at once, the experts the VRAM does not hold in pinned host RAM; images ([NemoChonk Nano](#nemochonk-nano-95b-a7b)) |
| `nemochonk-nano-gguf` | The same model from ISTA-DASLab's GGUF `IQ3_XXS`, for a PC with less RAM: about 9 GiB of experts in host RAM instead of 25, about half the decode speed |

- **The file**: `QJET_CONFIG`, by default `config/qjet.toml` (Docker mounts `config/` at `/config`; the Windows
  package: `qjet.toml` next to the program), with the global settings and the profile to use. Start from
  `config/qjet.example.toml`. An update does not touch it. A relative `hf_home` is from the folder of the file.
- **Your profiles**: one file each, `profiles/NAME.toml` next to that file (`config/profiles/`; the Windows package:
  `profiles\` next to the program), of the same form as the shipped ones in `frontend/profiles/`: `description` at the
  top, then the tables `[model]`, `[engine]`, `[scheduler]`, `[request_defaults]` and `[env]`. A profile has all its
  settings in its file: what it does not set is the built-in default, never another profile's (so a profile means the
  same on every machine and after updates). The name of the file is the profile's, and it cannot be a shipped one's:
  to change a shipped profile, copy it (`config.py copy qwen4-35b mine`). An update does not touch `profiles/`.
- **The profile** the engine starts with: `profile = "NAME"` at the top of the file, or `QJET_PROFILE`. Without one,
  the server runs on the built-in defaults and the variables, as before profiles existed (the Windows package chooses
  `qwen3.8-27b`, the same settings).
- **Order**, the later winning: the built-in default (some depend on the model: the next tables; the Windows package
  adds its own, [below](#windows-package)) → the global settings → the profile → a variable
  of the environment that is set and not empty (`.env` with Docker) → for `[request_defaults]`, the request's own
  value. A table such as `chat_template_kwargs` merges key by key; when a
  request sets its reasoning (`reasoning_effort`, Anthropic `thinking`, `chat_template_kwargs.enable_thinking`),
  the profile's reasoning settings do not apply to it.
- `GET /admin/config` lists the profiles and each setting in effect with where it came from;
  `python frontend/config.py show` does the same without a server, `list` lists the profiles, `env` prints the
  variables a profile sets, `set KEY VALUE [--profile NAME]` writes one into the file or a profile of yours (keeping their comments),
  `copy NAME NEW` makes a profile of yours from another, and `export` and `import` share one
  ([below](#sharing-a-profile)).
- Unknown keys and bad values are not applied: the server goes on with the settings it has and names the file and the
  key (in the log, `GET /admin/config`, the stats page and `state/qjet.state.json`). At its start it uses the copy of the
  last settings that applied (`state/last-good/`), or stops with the key named when there is none. A profile's `[env]` table passes other variables
  (such as the [development switches](#development-switches)) to the server and the engine; variables of the
  environment win over it, including those `compose.yaml` sets with a value.
- With Docker, `HOST`, `PORT` and the weights folder stay in `.env` and `./hf`: compose publishes the port and mounts
  the folder before the server reads the file. The image sets `HOST=0.0.0.0`, `PORT=8000` and `HF_HOME=/hf` inside
  the container, so `host`, `port` and `hf_home` of the file do not apply there. The server's log names every setting
  of the file that a variable of the environment overrides.

```toml
# config/qjet.toml
profile = "agents"

[server]
idle_unload_s = 1800
```

```toml
# config/profiles/agents.toml (python3 frontend/config.py copy qwen4-35b agents, then changed)
description = "Qwen4-35B-A3B, 8 requests at once, no reasoning by default"

[model]
weights = "unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL"
spec = "dflash2"
vision = "host"

[engine]
kv_dtype = "fp8"
max_tokens = 262144
max_seqs = 8
idx_dtype = "fp8"
ple_io = "ssd"

[request_defaults]
temperature = 0.7
chat_template_kwargs = { enable_thinking = false }
```

### Sharing a profile

A profile is its file, so sharing one is sending the file. `python3 frontend/config.py export NAME > NAME.toml` writes
any profile's file (a shipped one too), and on the other machine `python3 frontend/config.py import NAME.toml` checks
it (keys, types, ranges, the name) and copies it into `profiles/` under its name (`--name` another; `--replace` one of
yours of that name). It then prints what to look at before using a profile from someone else: the weights it
downloads at the start, its context and requests at once, and the pinned host RAM it takes. A profile with an `[env]`
table, variables passed to the engine that nothing checks, is imported only with `--allow-env`, after you have read
them. Choose it with `python3 frontend/config.py set profile NAME`, the stats page or the tray app. (Windows package:
`python\python.exe app\frontend\config.py ...` in its folder, or copy the file into `profiles\`; Docker: the same
commands in the checkout, or `docker compose run --rm serve python frontend/config.py --config /config/qjet.toml ...`.)

A file copied into `profiles/` by hand is a profile too; the server checks it when it starts or switches to it.

**Moving from variables.** Settings in `.env` keep working: a variable wins over the file. To move them into the
file, where a profile switch can change them (only while there is no `config/qjet.toml`):

```bash
python3 frontend/migrate_config.py --legacy .env   # config/qjet.toml with [server], and config/profiles/custom.toml:
                                                   # the shipped profile of WEIGHTS' model with your values, chosen
python3 frontend/config.py show                    # each setting and where it comes from
```

Then delete from `.env` the lines that moved, except `HOST`, `PORT` and `SERVE_TAG` (compose reads them), and
restart the server (`docker compose up -d serve`).

**Settings of older versions.** The profiles of v0.11.0 were tables `[profiles.NAME]` in `qjet.toml`, which could
`extends` another. The updates (`scripts/serve.sh update`, the Windows package's `update.cmd`) rewrite them with
`frontend/migrate_config.py`: each becomes `profiles/NAME.toml` with all its settings (what it took from another
written out), a table of a shipped profile's name becomes the profile `NAME-custom` (chosen if that one was), and the
old file stays as `qjet.toml.old`. Without the update scripts (`git pull` and `docker compose pull`), the server stops
with the command to run: `docker compose run --rm serve python frontend/migrate_config.py`.

## Global settings

The top level and `[server]` of the file: the server and the machine, the same whatever profile runs, for both models.

**Key** is the name in the file (under `[server]`, except `profile`). **Variable** is the environment variable of the same setting, which wins over the file: for `.env` with Docker, the shell, or a test run; the code reads the variables, and the server sets them from the file.

| Key | Variable | Default | Takes effect | Meaning |
| --- | --- | --- | --- | --- |
| `profile` | `QJET_PROFILE` | unset | engine restart | The profile the engine starts with (none: the built-in defaults) |
| `host` | `HOST` | 0.0.0.0 run directly; 127.0.0.1 with Docker and the Windows package | server restart | Address to listen on. `0.0.0.0`: the network ([Using it from other machines](#using-it-from-other-machines)). With Docker, the address published on the host: the server in the container always listens on all its addresses |
| `port` | `PORT` | `8000` | server restart | Port of the API and the web UI. With Docker, the port published on the host; in the container it stays 8000 |
| `hf_home` | `HF_HOME` | the Hugging Face default; Windows package: huggingface in its folder | server restart | Hugging Face cache the weights are downloaded to and loaded from (Docker: ./hf, a symlink moves it) |
| `trusted_origins` | `TRUSTED_ORIGINS` | unset | server restart | Web origins (`scheme://host[:port]`, comma-separated; `*`: any) whose pages may send POST requests from a browser, besides the server's own. The server sends no CORS headers, so such a page can only send them, not read the answers ([Using it from other machines](#using-it-from-other-machines)) |
| `api_key` | `QJET_API_KEY` | unset | at once (admin API) | API key that every request except `/health` must send, as `Authorization: Bearer KEY` (OpenAI clients, Codex, Anthropic's `ANTHROPIC_AUTH_TOKEN`) or `x-api-key: KEY` (Anthropic's `ANTHROPIC_API_KEY`). Requests from this PC need it too. The stats page and the chat page ask for it once per browser. Unset: no key ([Using it from other machines](#using-it-from-other-machines)) |
| `engine_autostart` | `ENGINE_AUTOSTART` | true; the tray app: false | server restart | 0: the server starts with the engine stopped (no VRAM in use). Requests get 503 until it is started at `/ui` or with `POST /admin/engine`; with `ENGINE_IDLE_UNLOAD_S` above 0, the first generation request loads it instead |
| `idle_unload_s` | `ENGINE_IDLE_UNLOAD_S` | 0; the tray app: 1800 | at once (admin API) | Seconds without a request after which the engine stops and frees its VRAM; the next generation request loads it again and waits for it ([Unloading when idle](#unloading-when-idle)). 0: off, the engine stays ready |
| `stats_sample_s` | `STATS_SAMPLE_S` | `1.0` | server restart | Seconds between the GPU samples (NVML: utilization, power, clocks, temperature, memory) of the stats page `/ui`; the last 10 minutes are kept. 0: no sampling (the page still shows requests, VRAM and the log) |
| `api_dump_dir` | `API_DUMP_DIR` | unset | server restart | Debugging: write the body of every POST to this directory, created if missing (to see what a client sends; may contain personal data). In the Windows package, a full path in `qjet.toml` (`server.api_dump_dir`) |
| `wddm_margin_gib` | `WDDM_MARGIN_GIB` | `0.6` | engine restart | VRAM kept free for the display driver |
| `ram_reserve_gib` | `QJET_RAM_RESERVE_GIB` | `2.0` | engine restart | Host RAM kept available: the engine does not start if the pinned host memory it would add (Qwen4-35B-A3B's `QWEN4_EXPERTS_RAM_GIB`) leaves less than this available. Pinned memory is never swapped out, and a host that swaps stalls everything |
| `load_threads` | `QJET_LOAD_THREADS` | `8` | engine restart | Threads that read the weight files ahead of the uploads (the bytes loaded are the same with any number). On WSL2 one read stream from a Windows drive (`/mnt/d`, virtiofs) gets 1.2–1.5 GB/s; 4 to 16 threads reach the filesystem's 2.6–2.8 GB/s, and the engine starts in about 10 s instead of 18–21 s. A copy of the weights on the Linux file system, `cache/weights/<org>--<name>/<revision>/` (`cp -L` of the HF snapshot; used before the HF cache when present; the serve container sees it when `compose.override.yaml` mounts `./cache/weights:/work/cache/weights:ro`), starts in about 3.3 s while it is in the page cache |
| `open_ui` | `OPEN_UI` | `true` | server restart | Windows package, start.cmd: open the web UI at the start |

## Profile settings

The tables of a profile's file (`[model]` and so on; the top level has `description`). Each setting but `[request_defaults]` also has a variable, which wins over every profile. **Models** says which model a setting is for: a setting of the other model's is ignored (the server's log and `config.py show` say so), and a default that differs by model is given for each.

### `[model]`: the model

| Key | Variable | Models | Default | Takes effect | Meaning |
| --- | --- | --- | --- | --- | --- |
| `weights` | `WEIGHTS` | both | `"gdnfp4"` | engine restart | `gdnfp4`: GDN projections in NVFP4, attention projections FP8 ([juzbox/Qwen3.8-27B-NVFP4-GDN](https://huggingface.co/juzbox/Qwen3.8-27B-NVFP4-GDN), pinned revision, `scripts/download-weights.sh`; PQ-14). `nvidia`: NVIDIA's checkpoint as is (GDN / attention projections FP8). A GGUF, named as llama.cpp's `-hf` names it: `ORG/NAME:QUANT` or `ORG/NAME@REVISION:QUANT` (e.g. `unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_XL`), or a `.gguf` file; everything from it, llama.cpp's blocks as they are, the tokenizer and chat template from its header and the vision tower from the repository's `mmproj-BF16.gguf` (see [GGUF files](#gguf-files); `scripts/download_weights.py --weights ORG/NAME:QUANT` fetches both). unsloth's `UD-Q4_K_XL` (17.7 GB) is closer to the BF16 original than gdnfp4 (golden KL 0.0071 against 0.043) but slower: prefill about 0.35 times, decode about 0.85 times. `quasar`: the QUASAR-QAT checkpoint, every projection NVFP4, weaker at parallel tool calls (`scripts/download-weights.sh --quasar`; its BF16 `lm_head` is replaced by NVIDIA's NVFP4 one through `Q27_LM_HEAD_CKPT`). Or another NVFP4 checkpoint of Qwen3.8-27B on the Hugging Face Hub, e.g. a fine-tune: `ORG/NAME` (its main branch) or `ORG/NAME@REVISION`, downloaded with `scripts/download_weights.py --weights ORG/NAME` (which first checks that the engine takes it) or `scripts/download-weights.sh --repo ORG/NAME` (see [Other checkpoints](#other-checkpoints)). A GGUF of Qwen4-35B-A3B, named the same way, e.g. `unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL` (both files, the n-gram table in pinned host memory: 11.5 GB of RAM), with RadixArk's DFlash 2 drafter (`libqwen4.so`; see [Qwen4-35B-A3B](#qwen4-35b-a3b)). `nemochonk`: Mistral's release of NemoChonk Nano 95B A7B, or a GGUF of it (see [NemoChonk Nano](#nemochonk-nano-95b-a7b)). Or a model directory inside the container. From Python: `qwen27b.weights.engine_target(...)`; scripts take `--weights` |
| `spec` | `SPEC` | both | dspine (dflash2 when only DFlash2 is downloaded); Muse Glimmer: dflash2 when its drafter is downloaded, else none | engine restart | `dspine` (speculative decoding with the DSpine draft, `tencent/Qwen3.8-27B-DSpine-b16`: blocks of up to 16, adaptive width; Qwen3.8-27B only), `dflash2` (the DFlash2 draft, blocks of 8; Qwen4-35B-A3B: the drafter `drafter` names, Muse Glimmer: its DFlash 2 drafter), `mtp` (NemoChonk: the MTP block of the checkpoint, up to 3 drafts per step) or `none`. A `dspine` of a Qwen4-35B-A3B or Muse Glimmer profile counts as `dflash2`. Unset with only DFlash2 downloaded (a checkout from before DSpine became the default), the server uses DFlash2 and logs a warning; `scripts/download-weights.sh` gets DSpine |
| `drafter` | `QWEN4_SPEC` | Qwen4-35B-A3B | dflash:7 | engine restart | the drafter of the speculative steps (`spec_begin` / `spec_step`; `dflash:D` with D 1..7, `mtp:D`, `none` for plain steps). Default: `dflash:7` when the DFlash 2 drafter is loaded, else `mtp:3`. `Engine.spec_set_drafter` changes it at run time; the server loads only the drafter it names. Measured (greedy, 384 tokens, one request): DFlash 2 D 7 suits structured output and code (747 JSON / 589 code tok/s), MTP D 3 (unsloth's updated MTP GGUF of 2026-12-07) English prose (512; DFlash 2 476) and continuing a document (629 Python, 417 English); Japanese chat is about even (437; DFlash 2 457) |
| `vision` | `VISION` | both | Qwen3.8-27B `"host"`; Qwen4-35B-A3B `"host"`; Muse Glimmer 1.5 30B `"host"`; NemoChonk Nano 95B A7B `"disk"` | engine restart | Image input. `host`: the vision tower's BF16 weights (0.86 GiB) stay in pinned host memory and are streamed to the GPU one layer ahead of the computation; the KV pool loses 192 tokens, small images take +13 ms (the copy is about 20 ms), 1024x1024 and larger +1–4 ms; output identical to `bf16`. `fp8`: E4M3 weights with per-row scales on the GPU, widened per layer (0.43 GiB; embedding error about 3x that of `bf16`, answers can change). `bf16`: BF16 weights on the GPU (fastest, 0.86 GiB). `off`: requests with images get HTTP 400 (the engine library's default). Activations and the weight staging (90 MiB) share the prefill's buffers. Muse Glimmer 1.5 30B: `host` keeps its tower's MXFP8 / NVFP4 matrices (1.6 GB) in pinned host memory, copied a layer ahead and widened to BF16 on the GPU, `fp8` and `bf16` keep the same matrices in VRAM: the same output and speed (a 1036x1036 image, 1,369 tokens: 175 ms); its workspace (0.58 GiB) is its own. NemoChonk Nano (images, no videos): `disk` reads its tower (3.3 GB) from the checkpoint for each image (0.3-0.7 s from the page cache or a fast SSD, about 3 s from a slow one) and keeps nothing in memory; `host` keeps it in pinned host memory; `off` |
| `mmproj` | `QJET_MMPROJ` | both (GGUF weights) | mmproj-BF16.gguf of the GGUF's repository | engine restart | A GGUF of either model: the mmproj GGUF of the vision tower (images and videos; `VISION`), BF16. Default: the first `mmproj*.gguf` by name next to the model GGUF or in its parent directory (unsloth's `mmproj-BF16.gguf` at the repository's root) |
| `served_model_name` | `SERVED_MODEL_NAME` | both | Qwen3.8-27B `"qwen3.8-27b"`; Qwen4-35B-A3B `"qwen4-35b-a3b"`; Muse Glimmer 1.5 30B `"muse-glimmer-1.5-30b"`; NemoChonk Nano 95B A7B `"nemochonk-nano-95b-a7b"` | engine restart | Name in `/v1/models` (requests may use any model name) |

### `[engine]`: memory and the engine

| Key | Variable | Models | Default | Takes effect | Meaning |
| --- | --- | --- | --- | --- | --- |
| `kv_dtype` | `KV_DTYPE` | both | Qwen3.8-27B `"nvfp4"`; Qwen4-35B-A3B `"fp8"`; Muse Glimmer 1.5 30B `"fp8"`; NemoChonk Nano 95B A7B `"fp8"` | engine restart | `nvfp4`, `fp8k_nvfp4v`, `fp8` or a 16-bit type: `bf16`, for Qwen4-35B-A3B `fp16`. Qwen4-35B-A3B (its sparse-attention KV; no BF16: `bf16`, the name of `fp16` up to v0.15.0, is read as `fp16` with a note in the log): its quality gate against llama.cpp (KL of prefill / decode tail) is 0.050 / 0.029 with FP16, 0.053 / 0.033 with FP8, 0.061 / 0.036 with `fp8k_nvfp4v` and 0.068 / 0.044 with NVFP4, so FP8 is its default; contexts on a 32 GB card with `MAX_SEQS=4`, the vision tower and the server's drafter (DFlash 2) and FP8 indexer keys (`QWEN4_IDX_DTYPE`): 148,480 (FP16) and the full 262,144 with FP8, `fp8k_nvfp4v` or NVFP4 (`MAX_SEQS=8`: 132,096 FP16, 243,712 FP8, 262,144 NVFP4), and FP8 / NVFP4 prefill about 4% faster than FP16. Qwen3.8-27B: `fp8k_nvfp4v` stores K in FP8 and V in NVFP4 (25 KiB per token): with the GGUF weights about half NVFP4's error (perplexity +0.44% against +0.63% for NVFP4 and +0.36% for FP8, KL 0.0074 to the BF16 original like FP8's) and 376,256 tokens at 262K (434,048 with `gdnfp4`; PK-7). NVFP4 holds about 1.7x the tokens of FP8 (589,888 against 339,968 at 262K with gdnfp4), prefills as fast or faster (+1 / +6 / +9% at 19K / 73K / 194K, P7-8), and costs a little KL against the BF16 original (0.0470 against 0.0445 with FP8 KV, both measured with the one-term `lm_head`); GSM8K, the Japanese set and needle retrieval are the same. BFCL `parallel` is about 3 points lower than FP8 on short prompts and the same after 32K / 96K of agent context (P4-11, P7-8, P7-9). NemoChonk Nano: `fp8` (the format the release is trained with, the default), `fp8k_nvfp4v` or `nvfp4`, no `bf16`: 5.7 / 4.7 / 3.7 KiB per token, and what the KV cache leaves free holds more experts (`nvfp4` frees 2 GiB at 1M tokens). Muse Glimmer 1.5 30B: the type of its 13 global layers (the sliding ones are BF16): `fp8` (the default), `fp8k_nvfp4v`, `nvfp4` or `bf16`, 6.5 / 5.1 / 3.7 / 13 KiB per token; `fp8k_nvfp4v` holds 1.28 times the tokens of FP8 and prefills nearly as fast, `nvfp4` holds 1.78 times and prefills long contexts about 30% slower (KL to SGLang 0.0434 / 0.0458 against 0.0425) |
| `max_tokens` | `MAX_TOKENS` | both | Qwen3.8-27B `262144`; Qwen4-35B-A3B `262144`; Muse Glimmer 1.5 30B `1048576`; NemoChonk Nano 95B A7B `131072` | engine restart | Context limit of one request (at most 262,144; Muse Glimmer and NemoChonk 1,048,576; Qwen4-35B-A3B 1,048,576, past what the VRAM holds with `QWEN4_KV_RAM_GIB`). If the KV pool cannot hold it, `MAX_TOKENS_FIT` lowers it; the value in effect is in the startup log (`max_tokens ... lowered to`) and in `/v1/models` (`max_model_len`) |
| `max_tokens_fit` | `MAX_TOKENS_FIT` | both | `true` | engine restart | 1: start with `MAX_TOKENS` lowered to what the KV pool holds (a multiple of 1,024). 0: fail to start instead (the service then restarts every 60 s). The engine library (`q27lib.Engine`) defaults to 0 |
| `max_seqs` | `MAX_SEQS` | both | Qwen3.8-27B `8`; Qwen4-35B-A3B `4`; Muse Glimmer 1.5 30B `8`; NemoChonk Nano 95B A7B `8` | engine restart | Requests the engine can run at once (Qwen3.8-27B 1–8, Qwen4-35B-A3B 1–32); more wait in a queue. How many actually run is decided while running (`ADMIT_KV`, `MIN_SEQ_TPS`, `target_seqs` of the admin API). Each request beyond the first has a 189.6 MiB parking area at the top of the KV pool, lent to the KV cache while unused (P7-13), so `MAX_SEQS=8` costs about 0.25 GiB of fixed per-request buffers. KV pool with gdnfp4, NVFP4 KV and DFlash2: 620,096 tokens with 4, 605,504 with 8 (DSpine's tables take about 3,600 tokens of it: 601,856 with 8) |
| `vram_budget_gib` | `VRAM_BUDGET_GIB` | both | free VRAM minus server.wddm_margin_gib | engine restart | VRAM budget and the margin kept free for the display driver. The budget is never above the automatic one (free − margin, at most 30.3 GiB for the process): beyond it the driver moves memory to system RAM without an error, about 7 times slower. A higher `VRAM_BUDGET_GIB` is lowered, with a line in the log |
| `min_kv_tokens` | `MIN_KV_TOKENS` | Qwen3.8-27B | `0` | engine restart | Do not start the engine if the KV pool would hold fewer tokens (other programs are using the GPU, or a low budget). 0: start with the KV pool that fits ([Too little VRAM](#too-little-vram)) |
| `kv_pool_tokens` | `KV_POOL_TOKENS` | Qwen3.8-27B | `0` | engine restart | KV pool size in tokens (0 = all the VRAM budget leaves). When set, it is the KV cache with every parking area in use; the pool is that plus the parking areas (P7-13) |
| `prefill_chunk` | `PREFILL_CHUNK` | both | Qwen3.8-27B `2048`; NemoChonk Nano 95B A7B `16384` | engine restart | Prefill chunk in tokens (Qwen3.8-27B: 8,192 is only 2.5% faster at 32K and needs 4x the activations, P5-4). NemoChonk Nano: the most tokens of a pass, in which every expert in host memory is copied to the GPU once at most; the engine halves it while host memory is short (the log says so), and a prompt with images, or beside other requests, runs 4,096 at a time |
| `state_host_cache` | `STATE_HOST_CACHE` | both | `4.0` | engine restart | GiB of pinned host memory for prefix-cache checkpoints (4 = 21 checkpoints of Qwen3.8-27B, 46 of Qwen4-35B-A3B; 0 disables the cache; the server sets 4 when unset, the engine library defaults to 0). The slots are not allocated at startup (pinning 4 GiB takes about 1.8 s on WSL2): one by one while the server is idle, or when a checkpoint needs one, while that leaves `QJET_RAM_RESERVE_GIB` of RAM available (with less, the cache does with the slots it has) |
| `checkpoint_interval` | `CHECKPOINT_INTERVAL` | both | `8192` | engine restart | Distance between checkpoints inside a long prompt (a multiple of 64) |
| `act_a4x2` | `Q27_ACT_A4X2` | Qwen3.8-27B: NVFP4 weights | `"off"` | engine restart | Values: `1` / `all`, `2` / `decode`; empty, `0` or `off`: one term. Quality mode: two-term NVFP4 activations (W4A4x2: the quantization of the activation plus that of what it left, one global scale) into every NVFP4 layer GEMM, not only the `lm_head`. The weights stay as they are; the activations are where most of the distance to the BF16 original comes from. `1`: every GEMM. Prefill runs each GEMM twice (and the MLP without the fused gate \| up kernel): about -45% at 19K and -39% at 73K tokens. Decode and verify-sized GEMMs (up to 64 rows: one sequence's verify and batched steps) run the two terms as one GEMM of twice the rows, reading the weights once, that sums each token's two terms: -1.3% without a draft, -3 to -4% with DSpine (steps +5 to 11%, partly won back by a longer acceptance); 1 / 4 / 8 concurrent requests (DSpine, `bench_concurrent.py` reason) -1% / -5 to -8% / -13%. `2`: only the decode / verify-sized GEMMs (64 rows or fewer); prefill as by default. On the golden prompts against the BF16 original (`golden compare` with the original first, `gdnfp4`, NVFP4 KV), KL 0.0570 -> 0.0321 with `1` (top-1 87.9 -> 90.9%); on 128 decoded positions per prompt 0.0558 -> 0.0326 (`1`) / 0.0360 (`2`). Same KV capacity (about 30 MB more activations). Speculative (chains) and plain greedy decoding stay identical. Read at startup of the engine: the stats page's [Start settings](#start-settings) (`act_a4x2`) change it with a restart of the engine |
| `deterministic` | `Q27_DETERMINISTIC` | Qwen3.8-27B | `false` | engine restart | Bit-identical output. By default a request decoding alone verifies a best-first tree of 16 rows (DSpine with FP8 / NVFP4 KV, `Q27_SPEC_TREE`), and while it copies the context, steps extended by a lookup continuation (`Q27_SPEC_EXTEND`); their attention sums its keys in another order than plain decoding, while steps shared with other requests verify chains. So the default guarantees the output distribution of plain decoding, and the same output for the same settings, seed and concurrency (e.g. a request running alone); greedy output can differ from plain decoding's, and a request's output can depend on the other requests running at once. `true`: chains only, every step bit-identical to plain decoding, alone or batched, with or without a draft, so the same prompt, settings and seed give the same tokens whatever else runs (DSpine about 8% slower: [Q27_SPEC_TREE](#other-variables); a file rewrite 1.4 to 2.2 times slower: [Q27_SPEC_EXTEND](#other-variables)) |
| `image_max_pixels` | `IMAGE_MAX_PIXELS` | both | `4194304` | engine restart | Images are resized to at most this many pixels (2048x2048 = 4,096 tokens, 370 ms in the vision tower; Muse Glimmer: also at most its processor's 4,096 tokens of 28x28 pixels) |
| `image_tokens` | `IMAGE_TOKENS` | both | 16,384, or what engine.prefill_chunk and engine.image_max_pixels need | engine restart | Rows of the image table (embeddings in pinned host memory, 10 KiB per token: 160 MiB). Not a limit on a request's images: the table holds the images near one prefill call (two prefill chunks and the largest image at each end), reusing the rows of those the prompt has passed. An image larger than the table: HTTP 400. Unset or empty: 16,384, or what `PREFILL_CHUNK` and `IMAGE_MAX_PIXELS` need when that is more |
| `video_max_tokens` | `VIDEO_MAX_TOKENS` | both | the checkpoint's 12,288 | engine restart | Tokens of a video at most (the pixels of all its sampled frames together, 2,048 per token; the checkpoint's `size.longest_edge`), besides the time stamps of its pairs. A pair of frames takes at most 768 tokens all the same, so a video of up to 16 pairs (16 s at 2 frames per second) keeps its size; longer ones get larger frames. A request's `mm_processor_kwargs.size.longest_edge` replaces it for that request ([Long videos](#long-videos)). Muse Glimmer: not used (a pair takes at most 256 tokens, the video at most `VIDEO_MAX_FRAMES` frames) |
| `video_max_frames` | `VIDEO_MAX_FRAMES` | both | the checkpoint's 768 | engine restart | Frames sampled from a video at most (2 per second until then), and the most a request's `num_frames` / `min_frames` / `max_frames` may ask for (Muse Glimmer: the checkpoint's 600, 300 pairs of at most 256 tokens) |
| `idx_dtype` | `QWEN4_IDX_DTYPE` | Qwen4-35B-A3B | `"fp8"` | engine restart | the sparse attention's indexer keys in the KV cache: `fp8` (raw keys E4M3, the pooled keys of 4 tokens BF16; 192 bytes per token and layer, the server's default), `bf16` (both BF16, 320 bytes) or `fp32` (640 bytes, the library's default). The raw keys only feed the pooled ones (mean, RMSNorm, RoPE), which score the groups each token attends. Quality gate with FP8 KV (KL of prefill / decode tail against llama.cpp): 0.0525 / 0.0329 with `fp32`, 0.0528 / 0.0342 with `bf16`, 0.0532 / 0.0339 with `fp8`; the same prefill and decode speeds; 16 needles at 251K tokens: 14 found with `fp32` and `fp8`, 16 with `bf16` |
| `ple_io` | `QWEN4_PLE_IO` | Qwen4-35B-A3B | ssd | engine restart | where the n-gram table's rows come from. `ram`: the whole table (11.5 GB; 15.4 GB for `UD-Q5_*`, 21.8 GB for `UD-Q6_*` and `Q8_0`) in pinned host memory, read by the GPU over PCIe. `ssd` (default: host RAM is better spent on `QWEN4_EXPERTS_RAM_GIB`): the table stays in its file and the 16 rows a token needs are read on demand (around the OS's file cache: Linux `O_DIRECT` with kernel AIO; Windows `FILE_FLAG_NO_BUFFERING` with IoRing for a step's rows, overlapped reads on a completion port where IoRing is missing, and threads for a prompt's rows read ahead), for hosts with less RAM: the process then needs about 0.7 GB of host RAM instead of 12 GB. A GPU kernel hands each forward's row ids to a host thread through mapped memory and waits for the rows (no host callback), behind the embedding and the first layer. The outputs are identical to `ram`. RTX 5090 at 400 W: Windows native with the table on an NVMe drive, decode 2–3% slower (16 rows take about 0.11 ms), the first prefill of a 16K prompt 11% slower (13,300 against 14,900 tokens/s; rows of the next chunks are read ahead), a repeated one 5%; under WSL2 with the table on the Linux file system (a virtual disk, 16 rows 0.3–0.4 ms), decode 5–9% and the first prefill 19% slower. From a Windows drive under WSL2 (`/mnt/d`, virtiofs) random reads are about a quarter as fast, so keep the table on the Linux file system for long prompts. A failed read of the file ends the engine process (the server restarts it) |
| `experts_ram_gib` | `QWEN4_EXPERTS_RAM_GIB` | Qwen4-35B-A3B | 0 | engine restart | GiB of routed experts kept in pinned host memory instead of VRAM (0: none), which leaves that much more VRAM for the KV cache (`MAX_TOKENS_FIT`). The least used experts go first, by a routing calibration built into the library (decode of chat, code, structured output and prose, English and Japanese); the MoE kernels read an expert in host memory over PCIe themselves (the same kernels and arithmetic: the outputs are identical to keeping every expert in VRAM). The experts total 19.9 GiB (1.8–2.1 MiB each). RTX 5090 at 400 W, WSL2, static placement: with 2 GiB decode 2% and DFlash 2 steps 3–11% slower; with 4 GiB decode 2–5%, DFlash 2 12–33% and four requests 34% slower, prefill 3%; with 8 GiB decode 12–20%, DFlash 2 54–78% and prefill 24% slower (a speculative verify reads 24–106 experts per layer, so it reaches the ones in RAM more often). Needs `QJET_RAM_RESERVE_GIB` of RAM left |
| `experts_adapt` | `QWEN4_EXPERTS_ADAPT` | Qwen4-35B-A3B | 1 (1:32:2:16) | engine restart | `libqwen4.so` with `QWEN4_EXPERTS_RAM_GIB`: move experts between VRAM and host memory as the routing changes: decode and verify assignments are counted on the GPU, and periodically the most used experts in RAM of a layer swap places with its least used ones in VRAM (decayed counts), between steps (the outputs stay identical). A request's own speculative steps swap up to 32 experts every step (their few experts a layer follow the text, so a larger budget pays); plain decode and batched steps of several requests up to 16 every 2 steps (the requests' union is wide: more swaps only churn). `0`: the static placement only; `every:swaps` sets both, `every:swaps:every:swaps` the single request's then the others' (default `1:32:2:16`). RTX 5090 at 400 W, WSL2, DFlash 2 steps of one request vs all in VRAM: with 4 GiB in RAM 7–13% slower (static placement 12–33%), with 8 GiB 12–37% (static 54–78%); four requests batched: 29% and 72% (static 34%, 79%). After the topic changes, a request's speed drops below the static placement's for the first ~100 tokens and catches up within ~300–500. The copies run beside the steps (`QWEN4_EXPERTS_SWAP_ASYNC`, see Other variables) |
| `experts_stage` | `QWEN4_EXPERTS_STAGE` | Qwen4-35B-A3B | 8 tokens per MiB of a layer's experts in RAM | engine restart | `libqwen4.so` with `QWEN4_EXPERTS_RAM_GIB`: a forward of at least this many tokens (a prefill chunk) copies each layer's experts in host memory into one of two VRAM buffers (the size of the largest layer's share) on a copy stream while the layer before runs, instead of reading them over PCIe inside the GEMMs (the same kernels: identical outputs). `0`: never. Unset: 8 tokens per MiB of the average layer's share (1638 tokens with 8 GiB in RAM, 819 with 4), where the copy starts to hide behind the GEMMs; shorter forwards would copy experts they do not use. RTX 5090 at 400 W, WSL2, 4096-token chunks: 16K prefill with 8 GiB in RAM 12.4K → 16.0K tokens/s (all in VRAM: 16.5K), with 4 GiB 16.0K → 16.2K |
| `experts_lend_gib` | `QWEN4_EXPERTS_LEND` | Qwen4-35B-A3B | 0 | engine restart | GiB of VRAM experts the KV pool may borrow (0: none). The pool starts at what the free VRAM holds (`MAX_TOKENS` at most) and, when it runs out of pages, grows past it: prefix-cache checkpoints go to host RAM first (`QJET_KV_RAM_GIB`), then the pool grows into free VRAM, then checkpoints are dropped, then the prefill staging buffers of `QWEN4_EXPERTS_STAGE` are lent (prefill then reads the experts in RAM over PCIe), and only then the least used experts move (64 MiB at a time) to pinned host memory and lend their VRAM: experts are lent for the running and parked requests, not to keep the prefix cache. At a reset, pages only checkpoints hold move down into free ones, the free pages at the top are unmapped, the most used experts in RAM come back, and then the staging buffers. `MAX_TOKENS` may then be more than fits at the start. Outputs stay identical (the same kernels read the experts and the KV wherever they are). Without `QWEN4_EXPERTS_RAM_GIB` the experts keep their own layout (each layer's experts renumbered by how often the calibration uses them, so the least used are at the ends of the tensors): a layer reads them directly, as without lending, while none of its experts is lent, so lending costs no speed until it is used (RTX 5090, WSL2: the same decode speed as without it) and no VRAM; lending unmaps 2 MiB pages of the least used experts, and the layers they belong to then read their experts through pointer tables, and `QWEN4_EXPERTS_ADAPT` swaps the hot ones back in matrix by matrix; a layer with nothing lent any more puts its experts back in place and reads them directly again. The load takes about 3 s more. With `QWEN4_EXPERTS_RAM_GIB` the VRAM experts are packed in 64 MiB chunks instead (the least used together; about 270 MiB unused at the chunks' ends) and every layer reads pointer tables already. The speed with some lent is about that of as many GiB in RAM (RTX 5090: 0.5 GiB lent 938 / 1119 tokens/s for DFlash 2 one / four sequences vs 1 GiB in RAM 943 / 1121; 3.5 GiB lent 765 / 826 vs 4 GiB in RAM 834 / 794). Needs CUDA virtual memory management (`QJET_KV_VMM` not `0`; WSL2 and Windows). `cache_stats` / the stats count the pages the pool can still grow by as free; the stats page shows the KV pool as mapped now, what it may still grow by, and the experts lent |
| `kv_ram_gib` | `QWEN4_KV_RAM_GIB` | Qwen4-35B-A3B | 0 | engine restart | GiB of pinned host memory the QSA KV pool may go on into once the VRAM (and `QWEN4_EXPERTS_LEND`) is used up, so `MAX_TOKENS` can be more than the VRAM holds (Qwen4-35B-A3B's native context is 1,048,576 tokens; with FP8 KV about 12 to 15 KB a token in RAM, by the indexer key type). The pool takes these pages last, 1024 pages (65,536 tokens) at a time, and gives them back at a reset when they are free. A host page keeps its K, V and raw indexer keys in RAM, mapped at the same kind of address as the VRAM pages (CUDA virtual memory with host-located memory), so the kernels and the page tables do not change and outputs stay identical; its pooled indexer keys, which the selection reads for every group on every token, stay in VRAM (about 0.7 KB a token, taken at load for the whole range). Decoding reads the 512 selected groups of each layer over PCIe directly (RTX 5090, WSL2: 146K tokens with 111K of them in RAM decode at 162 tokens/s against 173 with all in VRAM). Prefill (forwards of more than 16 rows) copies the sequence's host pages of each attention layer into a VRAM staging range (one layer's K and V for as many pages as one sequence may have in RAM, taken at load: about 1 GiB for 1M tokens with FP8 KV) and reads them there; the pages written before the forward are copied while the layers before the attention layer run (prefill 10.3 s against 10.1 s at 146K; 1,002,390 tokens in 127 s, all 8 needles found, decoding at 107 tokens/s without speculation). `QWEN4_KV_STAGE_MIB` makes the range smaller: a prefill layer then stages the pages its rows select most and reads the others over PCIe, which is much slower (146K: 64 MiB 67 s, 16 MiB 170 s). Needs CUDA virtual memory management (`QJET_KV_VMM` not `0`). Read at startup |
| `kv_stage_mib` | `QWEN4_KV_STAGE_MIB` | Qwen4-35B-A3B | one sequence's worth | engine restart | `libqwen4.so`, with `QWEN4_KV_RAM_GIB`: MiB of VRAM for the prefill staging range (unset: as many pages as `MAX_TOKENS` may put in host RAM; see `QWEN4_KV_RAM_GIB`). Read at startup |
| `ckpt_kv_ram_gib` | `QJET_KV_RAM_GIB` | Qwen4-35B-A3B | 0 | engine restart | Qwen4-35B-A3B: pinned host memory (GiB, allocated as needed) for the KV pages of prefix-cache checkpoints. When the KV pool runs out of pages, the least recently used checkpoint's pages move to host RAM instead of the checkpoint being dropped; a request that resumes it copies them back (the outputs are the same). Needs `STATE_HOST_CACHE` |

### `[scheduler]`: requests at once

| Key | Variable | Models | Default | Takes effect | Meaning |
| --- | --- | --- | --- | --- | --- |
| `admit_kv` | `ADMIT_KV` | both | `true` | at once (admin API) | 1: a waiting request starts only when the KV pool can take it: free pages plus pages held only by prefix-cache checkpoints must cover the remaining prompts of the running requests, `KV_RESERVE_TOKENS` of output per request, and one more parking area. With nothing running a request always starts. 0: start by count only (a request that later runs out of KV is suspended) |
| `kv_reserve_tokens` | `KV_RESERVE_TOKENS` | both | `4096` | at once (admin API) | Output tokens per request that `ADMIT_KV` keeps room for (or the request's remaining `max_tokens`, if smaller) |
| `min_seq_tps` | `MIN_SEQ_TPS` | both | `0.0` | at once (admin API) | Lower bound of tokens per second per request; 0 disables it. Another request does not start if it would push each below this. The prediction uses the measured speed at each number of running requests (decode turns, about the last 10 s); unmeasured counts are scaled from smaller ones by the step time |
| `decode_share` | `DECODE_SHARE` | both | `0.5` | engine restart | Seconds of decoding given to running requests per second of prefill, so output does not stall during a long prefill |
| `sched_quantum_ms` | `SCHED_QUANTUM_MS` | both | `50.0` | engine restart | Length of a decode turn (with `BATCH_DECODE=0`, the interval between requests' turns; a switch costs about 1 ms) |
| `batch_decode` | `BATCH_DECODE` | both | `true` | engine restart | 1: requests in decode advance together in one batched speculative step (P6-10; about 2.3x aggregate at 4 requests; each request's tokens are the same as alone). 0: requests take turns |

### `[request_defaults]`: a request's options

| Key | Variable | Models | Default | Takes effect | Meaning |
| --- | --- | --- | --- | --- | --- |
| `temperature` |  | both | `1.0` | the next request | Sampling temperature |
| `top_p` |  | both | `0.95` | the next request | top_p |
| `top_k` |  | both | Qwen3.8-27B `20`; Qwen4-35B-A3B `20`; Muse Glimmer 1.5 30B `64`; NemoChonk Nano 95B A7B `0` | the next request | top_k (0 or less: none) |
| `min_p` |  | both | `0.0` | the next request | min_p |
| `presence_penalty` |  | both | `0.0` | the next request | presence_penalty |
| `frequency_penalty` |  | both | `0.0` | the next request | frequency_penalty |
| `max_tokens` |  | both | up to the context limit | the next request | Output tokens of a request that sets none (OpenAI chat and Responses; Anthropic requests always set it; completions: 16) |
| `reasoning_effort` |  | both | the model's default (high) | the next request | reasoning_effort of a request that does not set its reasoning (none: no reasoning) |
| `chat_template_kwargs` |  | both | unset | the next request | chat_template_kwargs, merged key by key under the request's own |

## How settings work

**The settings live in the files; the server follows them.** The configurator, the stats page, the tray app, an editor
and `config.py set` all change `qjet.toml` or a profile's file, and the running server applies the change by itself
(it reads the files every second, and takes a change when they have stayed the same for a second, so a half-saved file
is not read). What a change takes depends on the setting (the "Applies" column of the tables above):

- **At once**: the API key, the unload when idle, the scheduler's admission settings and the request defaults.
- **The engine restarts**: another profile, and the engine's settings (weights, KV cache, context, requests at once,
  the draft model, ...). The server waits until no request runs, then restarts the engine with the new settings: the
  weights load again and the prefix cache is emptied.
- **The server restarts**: the global settings that the HTTP server or the process reads at its start (address, port,
  the models folder, ...). The server waits until no request runs, then starts itself again (the same process id), on
  the new address or port.
- **A file with an error** (a TOML syntax error, an unknown key, a value out of range, a profile that does not exist)
  is not applied: the server goes on with the settings it has, and says which file and key.
- **Settings whose files are missing** (weights or a draft model not downloaded) wait: the server goes on with the
  settings it has, says why, and tries again every 15 seconds, so they apply when a download ends. A server restart
  that the same change needs waits with it. At its start, the server takes the last settings that applied
  (`state/last-good/`) when the weights of the files are missing, and the files' settings wait the same way; with no
  such copy it stops and names the weights.
- A variable of the environment wins over the file (`.env` with Docker): a change of the file is then not applied. The
  server's log says so when the file changes, `GET /admin/config` and `qjet.state.json` (`settings.env`,
  `settings.shadowed`) say which variables win, and the configurator marks those settings ("fixed by MAX_SEQS") and
  warns before **Apply** saves a change that would do nothing.
- `state/` next to `qjet.toml` holds `qjet.state.json` (the server's state, the applied settings and any error, for
  the tray app and the configurator) and `last-good/`, a copy of the settings that last applied.

| | Docker (`serve`, `serve.sh`, `serve.cmd`) | Windows package: `start.cmd` | Windows package: tray app |
| --- | --- | --- | --- |
| The file | `config/qjet.toml` and `config/profiles/`, and `.env` next to `compose.yaml` (its variables win) | `qjet.toml` and `profiles\` next to the program | the same files |
| Changing the file | The configurator (`scripts/configurator.sh`), the stats page, an editor, `frontend/config.py set` | The configurator (`python\python.exe app\frontend\configurator.py --open`), an editor | **Settings** in the tray menu ([the configurator](#configurator)), or an editor |
| Order | The defaults, `qjet.toml`, then the shell's variables and `.env` | The defaults, the package's (`app\package.toml`), `qjet.toml`, then the environment | the same as `start.cmd` |
| Address and port | `HOST`, `PORT` in `.env`: the address published on the host | `server.host`, `server.port` | the same as `start.cmd` |
| Where the weights are | `./hf` (a symlink moves them; `HF_HOME` is `/hf` in the container) | `server.hf_home`, by default `huggingface\` in the folder | the same as `start.cmd` |
| Getting the weights | The configurator, or `scripts/download-weights.sh` | The profile's, downloaded at each start if missing | The configurator (**Settings** or **Models** in the tray menu) |
| `engine_autostart` default | true: loads at the start | true: loads at the start | **false: loads at the first request** |
| `idle_unload_s` default | 0: stays loaded | 0: stays loaded | **1800: unloads after 30 minutes** |

- The engine's Start, Stop and Restart (the stats page, `POST /admin/engine`) do not change settings. A restart from
  there fails the requests in flight; a restart for new settings waits for them.
- A profile switch restarts the engine on the profile's settings, also of another model or tokenizer: the server
  takes the new model's tokenizer, chat template and request defaults at the same time. The start settings of the
  stats page change the weights only to those of the same model and tokenizer; for others, switch the profile.
- With Docker, a change of `.env` or `compose.yaml` still needs `docker compose up -d serve` (or `scripts/serve.sh up`):
  the container's variables are fixed when it is created. Changes of `config/qjet.toml` and `config/profiles/` apply
  by themselves.
- Only variables listed in the `serve` service of `compose.yaml` reach the container. That is all of this page except
  `HOST` and `PORT` (published by compose, above), the Windows package's, and most of
  [Development switches](#development-switches): add those in `compose.override.yaml`.
- Names: the serving settings have no prefix (`WEIGHTS`, `KV_DTYPE`, ...). Switches of the shared engine code and
  runtime (kernels, memory, loading, video decoding, the library path) start with `QJET_`; switches of one model
  start with that model's prefix (Qwen3.8-27B: `Q27_`). The shared switches were called `Q27_*` before: the old names
  (`Q27_LOAD_THREADS`, `Q27_LIB`, ...) still work, with a warning in the log, when the new name is unset.

## Using it from other machines

By default Docker and the Windows package accept connections from this PC only. To use the server from other machines on
your network, set `HOST` to `0.0.0.0`:

| | What to do |
| --- | --- |
| Windows package, tray app | **Settings**, then **Address** `0.0.0.0` and **Apply**, or `host = "0.0.0.0"` under `[server]` in `qjet.toml` |
| Windows package, `start.cmd` | `host = "0.0.0.0"` under `[server]` in `qjet.toml`, then run it again |
| Docker on native Linux | `HOST=0.0.0.0` in `.env` next to `compose.yaml`, then `docker compose up -d serve`. Nothing else is needed |
| Docker under WSL2 | The same, and also one of the two settings below: WSL2 does not take connections from the network by default |

Use `0.0.0.0` rather than the PC's own address: the tray app and `scripts/serve.sh` check the server on `127.0.0.1`.

**Security:** without an API key there is no authentication. Anyone who can reach the port can use the model, and can
stop the engine and change its settings through the admin API and the stats page. It can also make the server fetch
image and video URLs from the server's network (including addresses only that machine can reach). Set an API key
(`api_key` under `[server]`, or `QJET_API_KEY`) when other machines can connect:

- Every request except `/health` must send it: `Authorization: Bearer KEY` (OpenAI clients, Codex, Anthropic's
  `ANTHROPIC_AUTH_TOKEN`) or `x-api-key: KEY` (Anthropic's `ANTHROPIC_API_KEY`). Requests from this PC need it too.
  Without it the answer is 401 in the API's own error format.
- The stats page (`/ui`) and the chat page (`/chat`) ask for it once and keep it in the browser as the `qjet_key`
  cookie (`SameSite=Strict`). A link can pass it after `#key=` (the part after `#` is not sent to the server).
- The key is shown masked in the logs, the stats page and `config.py vars`.

The traffic is plain HTTP, so the key and the conversations can be read on the network. Use the server only on a
network you trust (or behind a reverse proxy with TLS), and do not forward the port to the internet.

POST requests that a browser sends from a page of another site (an `Origin` header other than the server's own) get
403, so a web page you visit cannot use the server through your browser, even when it listens only on `127.0.0.1`.
API clients send no `Origin` and are not affected, nor is the built-in UI. Behind a reverse proxy, the proxy must pass
`Host` or set `X-Forwarded-Host`. `TRUSTED_ORIGINS` allows other origins.

**Windows Firewall:** the first start of the Windows package with `0.0.0.0` asks whether to allow Python; allow it for
private networks. If you closed that prompt, add a rule in an administrator PowerShell:

```powershell
New-NetFirewallRule -DisplayName "Qwen3.8-27B" -Direction Inbound -Protocol TCP -LocalPort 8000 -Action Allow
```

**Linux firewalls:** Docker publishes ports with its own iptables rules, ahead of `ufw` and `firewalld`'s usual rules, so
the port opens without a firewall rule and those tools' rules do not close it. To limit who can connect, use Docker's
`DOCKER-USER` chain or a firewall in front of the PC.

**WSL2** ([Microsoft's documentation](https://learn.microsoft.com/en-us/windows/wsl/networking)), either of:

- Mirrored networking (Windows 11 22H2 or later): add `networkingMode=mirrored` under `[wsl2]` in `%USERPROFILE%\.wslconfig`,
  run `wsl --shutdown`, and allow the port in an administrator PowerShell:

  ```powershell
  New-NetFirewallHyperVRule -Name "Qwen3.8-27B" -DisplayName "Qwen3.8-27B" -Direction Inbound -VMCreatorId '{40E0AC32-46A5-438A-A0B2-2B479E8F2E90}' -Protocol TCP -LocalPorts 8000
  ```

- A port proxy, in an administrator PowerShell, plus the Windows Firewall rule above. The WSL address can change when WSL
  restarts; run it again then.

  ```powershell
  netsh interface portproxy add v4tov4 listenport=8000 listenaddress=0.0.0.0 connectport=8000 connectaddress=(wsl hostname -I).Trim()
  ```

**On the other machine,** use the PC's address in place of `127.0.0.1`: the API at `http://<address>:8000/v1` (Anthropic
clients: `http://<address>:8000`), the stats page at `http://<address>:8000/ui` and the chat page at
`http://<address>:8000/chat`. With another `PORT`, change the port everywhere above.

## Other variables

Variables without a key in the file: tuning of the drafts, the engine's internals and the image's tag. A profile's
`[env]` table sets them as well ([Settings files and profiles](#settings-files-and-profiles)).

| Variable | Default | Meaning |
| --- | --- | --- |
| `Q27_DRAFT_BLOCK` | `16` | DSpine: rows of a single sequence's draft block (the last token and the drafted ones), 2..16 (DSpine was trained on 16; fewer rows verify faster). Batched steps (several sequences decoding) always draft 8 per sequence |
| `Q27_DRAFT_WINDOW` | `2048` | DSpine: the draft's context window (its attention and context ring), 256..8192. DSpine was trained with 8,192, but at a 32K context that accepted no more tokens than 2,048 and made each step 0.2-0.3 ms longer; its ring takes 160 MiB per sequence at 8,192, 40 MiB at 2,048 (as DFlash2's) |
| `Q27_SPEC_ADAPT` | `1` | Adaptive verify width when the draft's block is longer than 8 (DSpine): a sequence verifies `Q27_SPEC_ADAPT_LOW` (8) rows while the moving average of its tokens per step (`Q27_SPEC_ADAPT_ALPHA`, 0.125) is below `Q27_SPEC_ADAPT_DOWN` (4.0), and the full block again once it reaches `Q27_SPEC_ADAPT_UP` (4.5). Only past steps decide the width, so the output distribution is unchanged. `0`: always the full block |
| `Q27_SPEC_TREE` | `16` with DSpine and FP8 / NVFP4 KV, else `0` | Best-first verify tree for a single decoding sequence (`0`: chains): `N` (2..16) verify rows grown from the draft's 16 x 16 candidate tables, adding the drafted continuation of highest path probability one node at a time, instead of the draft's single chain (the adaptive width then does not apply). Batched steps and grammar-masked requests keep chains. Lossless: the target's own draws are accepted, so the output distribution is plain decoding's. With FP8 / NVFP4 KV the tree's attention runs on tensor cores with a per-row path mask; its rows sum their keys in another order than decode rows, so the output is not bit-identical to plain decoding (see [`deterministic`](#engine-memory-and-the-engine), `Q27_DETERMINISTIC=1` turns trees off); BF16 KV runs it on CUDA cores. Measured with gdnfp4, NVFP4 KV, 400 W, 6 prompts x 3 samplings x 256 tokens: DSpine with `16` +8.6% (greedy) / +8.1% (temperature 1) tokens/s against the adaptive chain (-1% on structured and edit prompts, up to +24%), +7.6% / +12% at a 16K context; DFlash2 with `16` +10% / +1% (edit -5%, so not its default). `12` loses on DSpine (structured prompts -23%) |
| `Q27_SPEC_EXTEND` | `16` with FP8 / NVFP4 KV, else `0` | Lookup extension for a single decoding sequence (`0`: off): up to `N` (0..30) verify rows after the draft's deepest path, holding the continuation of the latest earlier occurrence (at least 3 tokens long) of the tokens that end that path in the context, so a step can accept up to 32 tokens when the output copies the context (a file rewritten with small edits, quoted code). It starts on a match of 8 tokens or more once a step accepted the draft's whole path, goes on while the steps reach it and the match holds, and pauses for 2, 4, .. 64 steps after an extended step that took fewer than 2 continuation tokens (or a quarter of its other tokens); other steps verify as before. Lossless (the target's own draws are accepted). The extended steps verify as trees (tensor cores with path masks), so it is off with `Q27_DETERMINISTIC=1`, BF16 KV or `Q27_LOOKUP`; grammar-masked requests, requests with logprobs and batched steps do not use it. Measured with gdnfp4, NVFP4 KV, 400 W: a file rewrite (`bench_spec.py` edit prompt, 1000 tokens) x1.40 tokens/s with DSpine (15.7 -> 25.6 tokens per step) and x2.23 with DFlash2, x1.36 / x2.1 after 17K tokens of other files; code, JSON, prose, Japanese and a 16K-token summary within -1..+1% |
| `Q27_SPEC_ADAPT_BATCH` | `1` | DSpine, requests that step together: each verifies 4, 8, 12 or 16 rows, chosen from its own tokens per batched step at the rows it ran (a moving average per width; untried widths are extrapolated) and a model of the step's time (the GEMMs step up every 16 rows of the total), within the row budget (8 per request of `MAX_SEQS`). Masked (structured output) requests keep 8. Only past steps decide the rows, so the output distribution is unchanged. Needs `Q27_SPEC_ADAPT`. `0`: 8 rows each |
| `Q27_SPEC_CUT` | `1` | DSpine, batched steps of 2 or more requests without a grammar mask: after the draft, each request verifies only the prefix of its drafted rows (4, 8, .. or all) that maximizes the step's expected tokens per ms. The expected tokens come from the draft's own 16 x 16 tables (a calibrated per-position accept model, marginalized over the selector's draws), before any draw is looked at, so the output distribution is unchanged. Costs a host round trip between the draft and the verify (about 0.1 ms). `0`: every request verifies all the rows it drafted |
| `Q27_BATCH_DEV_ROWS` | `1` | Batched steps: the kernels read the requests' row layout from device memory (written by the step's CUDA graph from a host buffer), so one graph serves every split of the same shape (requests, total rows, longest request's rows) and a new split costs nothing. Outputs are the same as with `0`. In-process against `0` (the graph re-captured and updated for each new split, about 0.55 ms): four / eight requests greedy +2.0% / +0.5%, sampled +1.4% / +1.7%; four requests at a 16K context +1.3% / +1.0% (greedy / sampled). `0`: the layout is in the kernels' arguments |
| `Q27_SPEC_ADAPT_HYST` | `0.01` | `Q27_SPEC_ADAPT_BATCH`: a lane's rows change only when that raises the step's expected tokens per ms by more than this fraction (with `Q27_BATCH_DEV_ROWS=0`, each new split of the rows re-captures the step's CUDA graph, about 1.2 ms) |
| `Q27_SPEC_ADAPT_PERIOD` | `8` | `Q27_SPEC_ADAPT_BATCH`: batched steps between the decisions (between them the rows stay) |
| `Q27_SPEC_ADAPT_BATCH_ALPHA` | `0.03125` | `Q27_SPEC_ADAPT_BATCH`: rate of the lanes' moving averages. Slower than a single request's (`Q27_SPEC_ADAPT_ALPHA`) because the rule compares lanes: with 1/8, requests of one kind looked different by chance and traded rows at a loss (four sampled reasoning requests 5% slower) |
| `Q27_DRAFT_QUANT` | `fp4` | Draft linear layers: `fp4`, `fp8` or `bf16` (same acceptance, FP4 is fastest) |
| `Q27_DRAFT_VOCAB` | `bench/draft-vocab/vocab-128k.txt` | Candidate vocabulary of the draft (`tools/draft_vocab.py`); `none` for the full vocabulary |
| `QJET_DEVICE_FREE_BYTES` | set by the server | Free VRAM with other programs counted (NVML), which the engine's budget uses if it is below what `cudaMemGetInfo` says |
| `QJET_ROW_READ_THREADS` | (unset) | Tables read from their file on demand (Qwen4-35B-A3B with `QWEN4_PLE_IO=ssd`): read only with this many threads, instead of Linux kernel AIO / Windows IoRing (or a completion port) for small lookups. Windows reads lookups of more than 512 pages from 32 threads either way. Threads that sleep between lookups add about 0.4 ms to each on WSL2, 0.05–0.1 ms on Windows |
| `QJET_ROW_READ_STATS` | (unset) | `1`: at exit, print the reads of tables read on demand (calls, rows and time per call; the row cache's hits) to stderr |
| `SERVE_TAG` | `latest` | Tag of the serving image `ghcr.io/mkyt/qjet` (compose): `latest` (main), a version such as `1.0.0`, or `sha-<commit>`. `docker compose pull serve` fetches it; `--build` builds it from the checkout instead |

### Attention numerics

| Variable | Default | Meaning |
| --- | --- | --- |
| `QJET_ATTN_FP8` | empty | Prefill attention MMAs, read per call. Empty: `2` with FP8 KV, `3` with NVFP4 KV (`2` without the staging buffer). FP8 KV: `2` QK^T and P·V in FP8, `1` P·V only, `0` BF16. NVFP4 KV: `3` QK^T on native FP4 MMAs (Q quantized to NVFP4, K as cached, V from the E4M3 staging buffer; P7-8), `2` K and V rounded to E4M3 for FP8 MMAs, otherwise exact in f16. FP8 K + NVFP4 V KV: `2` only |
| `QJET_ATTN_FP4_STAGE` | 1 | NVFP4 KV prefill: `1` converts the context to an E4M3 staging buffer once per layer and chunk (mode 3: V only, 1 KiB per token of `max_tokens`, 256 MiB at 262K; with `QJET_ATTN_FP8=2` at startup K and V, 2 KiB per token, bit-identical to per-CTA conversion). `0`: convert in every CTA (mode 2). Sized at startup, read per call. FP8 K + NVFP4 V KV: V only, always; `0` is refused |
| `QJET_ATTN_TC_F8` | empty | Decode / verify attention MMAs, read per call. Empty or `1`: FP8 with FP8 and NVFP4 KV (P7-7; FP8 KV since P3-36), `0`: BF16 / f16 (a 16-row verify then takes two launches with FP8 KV). FP8 means Q in E4M3 with per-row scales, NVFP4 KV re-rounded to E4M3, P in E4M3: 8% faster speculative steps at 131K and at 8 x 32K, no change on golden or needle retrieval. FP8 K + NVFP4 V KV: always on |

## Long videos

By default a video is sampled as the checkpoint's processor does it: 2 frames per second, at most 768 frames and
12,288 tokens. That fits short clips, but a 10-minute 1080p video gets 224 x 128 pixels a frame. Two settings give a
video more of the context, `VIDEO_MAX_TOKENS` (T below) and `VIDEO_MAX_FRAMES` (F), with the sampling rate (fps) of
a request:

```bash
VIDEO_MAX_TOKENS=131072 VIDEO_MAX_FRAMES=2048 docker compose up -d serve
```

Or per request, within `VIDEO_MAX_FRAMES`:
`"mm_processor_kwargs": {"fps": 2, "max_frames": 2048, "size": {"longest_edge": 268435456}}`
(`size.longest_edge` is T in pixels: 2,048 per token; `num_frames` takes a frame count instead of `fps`).

### How a video becomes tokens

| Step | Rule | Depends on |
| --- | --- | --- |
| 1. Frames n | duration x fps, within 4..F (and the video's own frame count), rounded up to an even count | duration, fps, F |
| 2. Pairs | n / 2. The language model sees each pair of frames as one image, after its time as text | n |
| 3. Pixels per frame | min(768 tokens' worth, T x 2,048 / n) | T, n |
| 4. Frame size | the aspect ratio kept, both sides multiples of 32, within step 3; a smaller video is not enlarged | resolution, aspect ratio |
| 5. Tokens | (height / 32) x (width / 32) per pair, times the pairs | steps 1-4 |

Each pair also takes 8 to 11 tokens of text (its time, `<12.5 seconds>`, and the vision start / end). The model
sees time in steps of a pair: 2 / fps seconds, or 2 x duration / F once the frames reach F.

### Three regimes

| Regime | When | Tokens per pair | Tokens of the video | Time step of the pairs |
| --- | --- | --- | --- | --- |
| A: the per-pair cap | n <= 2T / 768 (32 frames by default) | 768 (1152 x 640 for 16:9), or the video's own size | pairs x 768: grows with duration x fps, below T | 2 / fps s |
| B: the token bound | 2T / 768 < n < F | about 2T / n: smaller for longer videos and higher fps | about T | 2 / fps s |
| C: the frame bound | duration x fps >= F | about 2T / F | about T | 2 x duration / F s: coarser for longer videos |

- **Duration**: in A the tokens grow with it; in B the frames get smaller; in C the frames get farther apart.
- **fps**: sets the number of frames only. In B and C the total stays about T, so a higher fps trades frame size
  for finer time; in C it changes nothing.
- **T**: sets where A ends (T / 384 frames) and the frame size in B and C; videos in A do not change.
- **F**: sets where C starts (F / fps seconds) and its time step. Raising F without T gives more, smaller frames.
- **Resolution**: matters only when the video is smaller than step 3 allows (640 x 360 takes at most 220 tokens a
  pair); larger videos, 1080p or 4K, end up the same size, only the aspect ratio counts.
- The totals fall a little short of T because both sides are rounded down to multiples of 32 (10,752 of 12,288).

### Examples (1080p unless noted; frame size in parentheses)

| Video | Default (T 12,288, F 768) | T 131,072, F 2,048 |
| --- | --- | --- |
| 10 s, 2 fps | 10 pairs x 720 (1152 x 640) = 7,200 (A) | the same, 7,200 (A) |
| 60 s, 1 fps | 30 x 390 (832 x 480) = 11,700 (B) | 30 x 720 = 21,600 (A) |
| 60 s, 2 fps | 60 x 190 (608 x 320) = 11,400 (B) | 60 x 720 = 43,200 (A) |
| 60 s, 4 fps | 120 x 91 (416 x 224) = 10,920 (B) | 120 x 720 = 86,400 (A) |
| 10 min, 1 fps | 300 x 32 (256 x 128) = 9,600 (B) | 300 x 405 (864 x 480) = 121,500 (B) |
| 10 min, 2 fps | 384 x 28 (224 x 128) = 10,752; a pair every 1.6 s (C) | 600 x 209 (608 x 352) = 125,400; every 1.0 s (B) |
| 1 hour, 2 fps | 384 x 28 = 10,752; a pair every 9.4 s (C) | 1,024 x 120 (480 x 256) = 122,880; every 3.5 s (C) |
| 640 x 360, 60 s, 2 fps | 60 x 190 = 11,400 (B) | 60 x 220 (640 x 352, its own size) = 13,200 (A) |

For a long video, put it in B or C, where the total reaches T: raise T for detail in each frame, F (and fps) for
finer time.

### Limits and costs

- A long video needs no larger `IMAGE_TOKENS`: its pairs go through the image table a prefill call at a time (the
  frames are decoded once and kept in host memory until the prompt has passed the video).
- The tokens of the videos, their pairs' text included, must fit the context: 1,024 pairs add about 10K tokens of
  text.
- A frame takes at least about 4,300 pixels (about 4 tokens), so with a very high F and a low T (more than about
  0.48 T frames) the total goes above T. The defaults never get there.
- The resized frames are held in host memory while the video is encoded: 3 bytes per pixel, 6 KiB per token (about
  0.8 GiB for 131,072 tokens).
- The vision tower's time grows with the pairs and the prefill's with the tokens, as for a long text prompt; the
  pairs already in the prefix cache are not decoded or encoded again on the next turn.
- How well the model answers on many more frames or tokens than the checkpoint's defaults is the model's, not the
  engine's: compare on your own videos.

## Concurrency

- Up to `MAX_SEQS` requests run at once. Prefill goes to the request with the least prompt left; requests in decode
  advance together in batched steps (with `BATCH_DECODE=0` they take turns every `SCHED_QUANTUM_MS`).
- New requests wait until the KV pool can take them (`ADMIT_KV`). If the KV cache still runs out, the latest request
  (including the one that ran out) is suspended to a checkpoint and goes back to the head of the queue. When requests
  that arrive together share a prefix, the later one waits until the earlier one has passed it.
- Admin API (no authentication; Docker and the Windows package listen on 127.0.0.1 unless `HOST` says otherwise): `GET /admin/concurrency` returns the settings
  and the state (running, waiting, why requests wait, measured tok/s per number of running requests);
  `POST /admin/concurrency` changes `target_seqs` (1 to `MAX_SEQS`; lowering it does not stop running requests),
  `min_seq_tps`, `admit_kv` and `kv_reserve`. Changes survive an engine restart, not a service restart.
  Example: `curl -s -X POST localhost:8000/admin/concurrency -d '{"target_seqs": 4}'`.
- `/metrics` (Prometheus): among others `q27:target_seqs`, `q27:admission_blocked{reason=...}`,
  `q27:admission_waits_total{reason=...}`, `q27:cached_tokens_total`, `q27:reusable_tokens_total`.

## Stats page

`http://localhost:8000/ui` shows the server live in the browser (no authentication, like the admin API):

- GPU utilization, power against the limit, clocks and temperature (NVML), and the aggregate decode and prefill
  tokens per second, over the last 1 to 10 minutes.
- Device memory by owner: weights (by part of the model), the KV pool (pages of running requests, pages only
  prefix-cache checkpoints hold, parked sequence state, free), sequence state, activations, the CUDA context and
  runtime (CUDA graphs, libraries), other programs and the driver, and free memory, plus the pinned host pools. The
  pool sizes come from the engine's memory plan. The bar always shows the whole device from NVML, updated every
  second: without an engine, other programs and free memory; with one, what other programs take or release after it
  started is the change of the memory in use beyond the engine's own allocations (`cudaMemGetInfo`).
- Each running or waiting request: its context (tokens restored from the prefix cache, prefilled, still to run,
  generated, with the message boundaries), current and average prefill and decode tokens per second, tokens per
  speculative step, TTFT, time queued.
- A log of the finished requests (prompt, cached tokens and hit rate, output, TTFT, prefill / decode tok/s, finish
  reason, the start of the last user message) and of engine events (admission waits, preemptions, errors,
  restarts), the last 500 entries.

The page also starts, stops and restarts the engine (a start takes about 3.3 s with the weights in the page cache, about 10 s
reading them from a Windows drive under WSL2: see `QJET_LOAD_THREADS`). The engine process holds all the VRAM; the HTTP server
holds none, so stopping the engine frees the GPU for other work while the service and the page stay up. Requests in
flight fail with 503, and so do new ones until the engine is started again. The prefix cache is lost. The same from
a script: `curl -s -X POST localhost:8000/admin/engine -H 'Content-Type: application/json' -d '{"action": "stop"}'`
(`start`, `stop` or `restart`; `GET /admin/engine` returns the state: `stopped`, `loading`, `ready`, `restarting`
after a crash, `stopping`). The JSON content type is required, so that another web page cannot send the action as a
form.

### Unloading when idle

With `ENGINE_IDLE_UNLOAD_S` above 0 the engine stops after that many seconds without a generation request, so that the
GPU is free for other work, and the next generation request starts it and waits for it instead of getting 503. It is off by
default: the first request after an unload takes the load time longer (see above), and the prefix cache is lost, so
that request and the next ones with its context prefill from the start. Polling `/health`, `/metrics`, `/v1/models` or the stats page does not count as
a request and does not keep the engine loaded.

- `/health` answers 200 with `{"status": "unloaded"}` while unloaded (with `refused`, the reason, after a load that found
  too little VRAM) and `{"status": "loading"}` during such a load: the service can take requests.
  `GET /admin/engine` has `state: "stopped"`, `unloaded: true` and `idle_unload_s`.
- The memory plan is made when the engine loads, from the VRAM free then ([Too little VRAM](#too-little-vram)).
- A request waits at most 5 minutes for the load, then gets 503. Clients with a shorter timeout see their own timeout.
- `ENGINE_AUTOSTART=0` starts the server in this unloaded state: no VRAM in use until the first request.
- A stop from the stats page or `POST /admin/engine` stays until a start from there: requests get 503, as without this
  setting.
- The stats page tells these states apart (`engine unloaded`: the first request loads it; `engine stopped`: requests get
  503 until a start), shows the time left before an unload and why a load was refused, and changes the time under
  **Unload when idle** in the start settings. From a script:
  `curl -s -X POST localhost:8000/admin/settings -H 'Content-Type: application/json' -d '{"server": {"idle_unload_s": 600}}'`
  (0: off) writes it into the settings file, and it applies at once, the time running from then.

### Too little VRAM

The engine plans its memory once, when it loads, from the VRAM free at that moment, with other programs counted (NVML; CUDA
alone does not see them, on WSL2 or on Windows), and allocates nothing beyond that budget. NVML catches up with a program's
allocation within about 2 s, so a load in that moment can count too little. If other programs are using the GPU then, what
happens depends on the settings:

| Setting | Effect |
| --- | --- |
| Default | The KV pool takes what is left. If it cannot hold `MAX_TOKENS`, `MAX_TOKENS` is lowered as well (`MAX_TOKENS_FIT=1`) |
| `MIN_KV_TOKENS=N` | The engine does not start if the KV pool would hold fewer than N tokens (for scale: about 610K with nothing else on the GPU, nvfp4) |
| `MAX_TOKENS_FIT=0` | The engine does not start if the KV pool cannot hold `MAX_TOKENS` |

For scale, with the defaults (gdnfp4, nvfp4, `MAX_SEQS=8`), by the memory other programs use: nothing, a KV pool of about 610K
tokens; 6 GiB, about 230K and `MAX_TOKENS` lowered to about 230K; 8 GiB, 120K; from about 9 GiB the engine does not start, unless `MAX_SEQS` is lower.

An engine that does not start allocates no pools. With `ENGINE_IDLE_UNLOAD_S` set, the requests waiting for it get 503 with the
reason (also `refused` in `GET /admin/engine`), and the next request tries again; there are no retries in between. Without it,
the server retries as after a crash, up to every 60 s.

**This covers the load only, by design.** The engine does not watch the GPU afterwards. A program that starts allocating VRAM
while the engine is loaded can push memory to system RAM, its own or the engine's, without an error. Before starting other GPU
work, unload the engine (the stats page, `POST /admin/engine`, or `ENGINE_IDLE_UNLOAD_S`).

`GET /ui/stream` is the page's event stream (server-sent events) and `GET /ui/state` returns one snapshot as JSON.

### Start settings

The page's header shows the running engine's start settings (with the engine stopped, the next start's); clicking
them opens "Start settings". Its first row is the **profile** ([Settings files and profiles](#settings-files-and-profiles)):
choosing another one writes it into the settings file, and the server restarts the engine on it when the running
requests finish, also on another model ([How settings work](#how-settings-work)). The other rows are the profile's
engine settings; **Save to the settings file** writes the changed ones into the profile (a shipped profile is copied
first, to `profiles/NAME-custom.toml`, which becomes the one in use):

| Setting | Variable | Values |
| --- | --- | --- |
| `weights` | `WEIGHTS` | `gdnfp4`, `nvidia`, `quasar` (those downloaded), or the model directory the service started with |
| `kv_dtype` | `KV_DTYPE` | `nvfp4`, `fp8k_nvfp4v`, `fp8`, `bf16` (Qwen4-35B-A3B: `fp16`) |
| `spec` | `SPEC` | `dspine`, `dflash2`, `none` |
| `vision` | `VISION` | `host`, `fp8`, `bf16`, `off` |
| `max_seqs` | `MAX_SEQS` | 1 to 8 |
| `max_tokens` | `MAX_TOKENS` | 2,048 to 262,144 (lowered to what the budget holds, `MAX_TOKENS_FIT`) |
| `vram_budget_gib` | `VRAM_BUDGET_GIB` | `null` (automatic) or 4 GiB up to the automatic budget |
| `act_a4x2` | `Q27_ACT_A4X2` | `off` (empty / `0`, the default), `decode` (`2`), `all` (`1`): the quality mode, speed for accuracy ([`act_a4x2`](#engine-memory-and-the-engine)). The variable takes the names or the numbers |

Under every choice the page shows the longest context of one request and the KV pool all requests share if only that
setting changed, and for the settings as chosen the device pools against the budget. These come from the engine's own
memory planner (`q27_plan`: the pools of an engine start, nothing allocated or loaded, about 10 to 80 ms each), so
they are the numbers the startup log then prints. The free device memory they assume is the running engine's (before
its pools; a restart sees the same), or with the engine stopped the free memory NVML reports now less an engine's
CUDA context (about 1.2 GiB on WSL2, measured at each start). Qwen3.8-27B and Muse Glimmer are planned this way;
Qwen4-35B-A3B has no planner (its choices say "sized at load": `MAX_TOKENS_FIT` lowers the context when it loads, or
the load is refused). NemoChonk Nano's choices show the free host RAM they need and the decode speed instead
(`frontend/moe_plan.py`, [What fits](#what-fits)), since what a longer context takes there is host RAM. A row that
means nothing for the model (the quality mode) and the weights of other models are left out.

The page also shows when the settings file has an error, when settings wait for files, and when a restart waits for
the running requests. Changes of `/admin/concurrency` last until the engine restarts (`target_seqs` only while
`max_seqs` is the same). From a script:

- `POST /admin/settings` with `{"profile": "NAME", "values": {"engine.kv_dtype": "fp8"}, "server": {"idle_unload_s": 600}}`
  (each part optional; `null` removes a value): writes the settings files as the page does (`config.py set` does the
  same from a shell). The answer lists what was written and what it takes (`effect`: `now`, `engine` or `server`).
- `GET /admin/engine`: the state, `profile`, `running` (the running engine's settings), `settings` (the next start's),
  `at_start` (those the service started with), `config_keys` (their keys in the settings files),
  `weights` (null for each weight variant that can be loaded, else why not) and `device` (the free and total memory the
  plans assume).
- `POST /admin/engine/plan` with `{"settings": {...}}` (changes to the next start's settings): `plan` (`max_tokens`,
  `kv_tokens`, `budget`, `device` and `pools` in bytes, `fits`, or `error`), `variants` (the plans with each
  setting's other values), `weights` and `at_start`. `frontend/plan.py` answers the same without a server.
- `POST /admin/engine` with `{"action": "start" | "stop" | "restart"}`: the engine process, with the settings it has
  (requests in flight fail with 503). Settings and profiles change through the files (`POST /admin/settings`).

## Chat page

`http://localhost:8000/chat` is a simple chat page, to try the model in a browser without installing a client (like
llama.cpp's `llama-server`). It is one file with no external resources, served by the server itself, and calls
`/v1/chat/completions` from the same origin, so it needs no CORS or `TRUSTED_ORIGINS`.

- Streaming, the reasoning folded away (open while the model thinks), Markdown with tables and code blocks (with a
  copy button), and each reply's tokens, decode rate, prompt and cached tokens and accepted drafts (from `timings`).
- Images and videos: the attach button, paste or drop. They are sent as data URLs.
- Thinking: off (`chat_template_kwargs.enable_thinking: false`) or the reasoning effort, `low`, `medium` or `xhigh`
  (the default; `chat_template_kwargs.reasoning_effort`). It is one setting for all chats and can change within a
  conversation, from the next reply. The chat template puts the effort's instruction at the head of the prompt (none
  for `medium` and off, which therefore share a head), so a change to another head reads the conversation again
  unless the prefix cache still holds it from an earlier use of that setting.
- A system prompt, temperature, top-p and max tokens (empty: the server's defaults).
- The earlier replies' reasoning is sent back (`reasoning_content`), as the chat template expects, so it stays in the
  model's context and counts toward it.
- Stop (closing the stream cancels the request), regenerate the last reply, edit a message (the conversation is cut
  there).
- Conversations are kept in the browser's `localStorage`, on that browser only. Videos are not kept, and when the
  storage is full the images of the oldest conversations are dropped first; the text stays.
- The browser's tabs share the conversations: a save or a delete shows in the others. When two tabs change the same
  conversation at the same time, the one that finishes later is kept as a copy ("(copy)" after the title).

It is meant for trying the server and light use. For more (accounts, several models, documents, tools, conversations
on the server), use a full client such as Open WebUI with `http://<address>:8000/v1` as an OpenAI connection.

## Prefix cache

The server takes checkpoints at message boundaries and at the end of each generation; the next request resumes from
the deepest match. The log line `[api] prompt N tokens, cached C of R reusable` and the `q27:cached_tokens_total` /
`q27:reusable_tokens_total` metrics show how well it hits. Clients must send the previous turns' reasoning back, since
the chat template renders it.

## Other checkpoints

`WEIGHTS=ORG/NAME[@REVISION]` serves another NVFP4 checkpoint of Qwen3.8-27B from the Hugging Face cache. The engine
takes the layouts it already reads: the modelopt one of NVIDIA's checkpoint (projections in FP8 or NVFP4) and the
compressed-tensors one of QUASAR, with NVFP4 activations (W4A4) and the model's dimensions. A BF16 `lm_head` (kept by
QUASAR and its fine-tunes) is quantized to NVFP4 at load, with the block scales chosen for the smallest error (on
QUASAR: KL to the BF16 model 0.0469, against 0.0462 with NVIDIA's NVFP4 `lm_head`). An NVFP4 `lm_head`, either kind,
takes its activations in two terms (`Q27_LM_HEAD_A4X2`). The compressed-tensors
"mixed-precision" layout of unsloth's and Red Hat's checkpoints loads as well: FP8 weights with per-output-channel
scales (the GDN and attention projections, the last eight MLPs, unsloth's `lm_head`) run as they are, with the
activations quantized per token at run time as the checkpoint specifies (`gemm_fp8_scaled`, `skinny_fp8_scaled`);
an FP8 `lm_head` gives the logits itself, and the DFlash2 draft reads an NVFP4 copy of it made at load (with the
draft vocabulary, only to build its own head: the copy then lives in the KV pool during the load and takes no VRAM
afterwards). Weight-only checkpoints
(NVFP4A16), other engines' formats and checkpoints that mix in other types are refused with the tensor at
fault (GGUF files: [below](#gguf-files)). `scripts/download_weights.py` runs the engine's checks on the safetensors headers before it downloads anything
(it needs the engine library, `QJET_LIB`).

The stats page lists the downloaded checkpoints of the model under the start settings. The server keeps the tokenizer
of the weights it started with, so it starts an engine only on weights whose tokenizer has the same ids (vocabulary,
merges, added tokens); for a checkpoint with another one, start the server with `WEIGHTS` set to it. A
`tokenizer.json` that another transformers version rewrote (e.g. Huihui's abliterated checkpoint: another
pre-tokenizer pattern) counts as the same, and the server keeps its own. Prompts are rendered with the chat template
of the weights the engine runs (e.g. unsloth's, which merges several system messages and takes conversations without
a user message), switched with the engine. The DFlash2 draft was trained on the original
model: it stays correct on a fine-tune (the target model checks every token), but accepts fewer tokens the further
the fine-tune drifts.

## GGUF files

`WEIGHTS` takes a GGUF of Qwen3.8-27B (llama.cpp's `qwen35` export, a fine-tune's too) the way llama.cpp's `-hf`
names it:

| `WEIGHTS` | File |
| --- | --- |
| `ORG/NAME:QUANT` | the file of that quantization in the repository's main branch: its name ends with the tag (case-insensitive), e.g. `unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_XL` -> `Qwen3.8-27B-UD-Q4_K_XL.gguf` |
| `ORG/NAME@REVISION:QUANT` | the same at a commit, branch or tag |
| `ORG/NAME` | for a repository of GGUF files: `Q4_K_M`, as llama.cpp, or the repository's only model file |
| a path ending in `.gguf` | that file |

`scripts/download_weights.py --weights ORG/NAME:QUANT` downloads the one file and the repository's mmproj GGUF (the
vision tower, `mmproj-BF16.gguf`; not with `VISION=off`); nothing else is needed. The server makes `tokenizer.json`,
the chat template and the end-of-turn tokens from the GGUF's header (once per file, under
`$HF_HOME/qjet/gguf/`), and the engine reads the vision tower from the mmproj GGUF next to the model file
(`QJET_MMPROJ` names another). Before it downloads, the script reads the file's header (a few MB) and refuses a GGUF
the server would not run:

- another model than Qwen3.8-27B's text model (architecture, width, layers);
- block types the engine does not run. It runs Q4_0, Q4_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ1_S, IQ1_M, IQ2_XXS,
  IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL and IQ4_XS (and F32 for the norms and the GDN's small tensors), but no F16 or
  BF16 matrices. Of unsloth's files every one qualifies except `UD-Q8_K_XL` (BF16 attention projections and
  `lm_head`);
- another vocabulary than Qwen's (the byte-level BPE with Qwen's pre-tokenizer, its 248,044 normal tokens and the
  ids of the end-of-turn, vision and reasoning marks), or no chat template (`tokenizer.chat_template`);
- a file split in parts (`-00001-of-0000N`; `llama-gguf-split --merge` makes one file).

The server checks the same when it starts. Prompts are rendered with the GGUF's chat template
(`tokenizer.chat_template`) and its special tokens, as llama.cpp does. unsloth's differs from the original's: it
merges several system and developer messages, takes `reasoning_effort: high` as `xhigh`, and refuses tool-call
arguments given as a JSON string (the server always passes them parsed). The engine runs the text model only
(`blk.64`, llama.cpp's MTP layer, is not read). The vision tower needs the `mmproj-BF16` file (its matrices are BF16,
bit for bit the original model's; an `F16` or `F32` mmproj is refused).

Smaller files cost quality: golden KL to the BF16 original (13 prompts, 35,328 positions, KV bf16) is 0.0076 for
`UD-Q4_K_XL`, 0.0103 for `UD-Q4_K_M` and 0.090 for `UD-IQ3_XXS` (top-1 agreement 96.0 / 95.2 / 85.6%), within 0.001 of
llama.cpp's on the same files.

The weights take about the VRAM of their file (17.7 GB for `UD-Q4_K_XL`, 21.0 GB for `UD-Q5_K_XL`, 29.0 GB for
`Q8_0`), so the larger ones leave less for the KV pool (the engine lowers `MAX_TOKENS` to what fits, `MAX_TOKENS_FIT`), and
the largest may not fit with a draft model and the vision tower on a 32 GB card. `UD-Q4_K_XL`, `UD-Q4_K_M` and
`UD-IQ3_XXS` have been measured (quality and speed: [benchmarks.md](benchmarks.md#gguf-weights)); the other block
types run the same kernels.

Before v0.10.0 a GGUF of Qwen3.8-27B took its tokenizer, configuration and vision tower from the gdnfp4 checkpoint,
which the download fetched with it. Now everything comes from the GGUF and its `mmproj-BF16.gguf`: after the update,
run the download of the GGUF once more to add the mmproj file (0.9 GB; the Windows package does it at its next
start). gdnfp4 is then not needed for the GGUF.

## Qwen4-35B-A3B

Qwen4-35B-A3B is served from a GGUF, named in `WEIGHTS` as llama.cpp names one, with its own engine
library (`libqwen4.so`, `qwen4.dll`): the model is the one of the GGUF's header. The measured and tested one is
unsloth's `UD-Q4_K_XL` (24.7 GB on the GPU plus the 11.5 GB n-gram table in pinned host memory):

```bash
scripts/download-weights.sh --weights unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL   # into ./hf
WEIGHTS=unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL docker compose up -d serve
```

The download takes the two files of the quantization (the second holds the n-gram table), the repository's
`mmproj-BF16.gguf` (the vision tower; not with `VISION=off`), RadixArk's DFlash 2 drafter (0.8 GB; not with
`SPEC=none`) and, with `QWEN4_SPEC=mtp:D`, llama.cpp's MTP GGUF of the repository (2 GB; of unsloth's repository the updated MTP layer of 2026-12-07, at its own commit, whichever commit the model files are at): 37.9 GB by default. Before
that it checks the headers (`scripts/download_weights.py --check --all-quants --weights unsloth/Qwen4-35B-A3B-GGUF`
reads every one and says), and nothing else is needed. The engine reads every unsloth quantization but `UD-Q8_K_XL`
(BF16 experts) and `BF16`: the token embedding in IQ4_NL, Q5_K, Q6_K or Q8_0, the n-gram table in IQ4_NL (11.5 GB),
Q5_1 (15.4 GB, `UD-Q5_*`) or Q8_0 (21.8 GB, `UD-Q6_*` and `Q8_0`). Only `UD-Q4_K_XL` is measured. The quantizations
that share a table share its file: a second one links it rather than downloading it again. What the VRAM holds
besides the weights, with the default profile (262K tokens, 4 requests, DFlash 2, images), estimated from the
headers:

| Quantization | Weights in VRAM | The default profile |
| --- | ---: | --- |
| `UD-IQ1_S` to `UD-Q4_K_M` | 9.2 to 22.0 GiB | fits, with room for a longer context (1M in VRAM up to `UD-IQ2_M`) |
| `UD-Q4_K_XL` | 23.0 GiB | fits (measured) |
| `UD-Q5_K_S` | 24.1 GiB | about 180K tokens in VRAM; 262K with the KV cache and about 5 GiB of experts in host RAM |
| `UD-Q5_K_M`, `UD-Q5_K_XL` | 25.1, 25.9 GiB | about 85K and 15K tokens in VRAM; 262K with host RAM as above (6, 6 GiB of experts) |
| `UD-Q6_K`, `UD-Q6_K_XL` | 27.0, 28.3 GiB | only with experts in host RAM (about 7 and 9 GiB, `engine.experts_ram_gib`) |
| `Q8_0` | 35.3 GiB | only with about 16 GiB of experts in host RAM, the n-gram table on the SSD |

The configurator's plans size the host RAM from these (`frontend/models/qwen4_moe.toml`). The tokenizer is made from the GGUF's
vocabulary (the same ids as Qwen3.8-27B's), with the GGUF's chat template (the compatible Jinja template of Qwen4's
chat protocol), into `$HF_HOME/qjet/gguf/`. A path to the first `.gguf` file works too, with the second next to it.
The server serves one model at a time: a profile switch (`POST /admin/engine` with `profile`) changes it with an
engine restart. Compared with
Qwen3.8-27B:

| | Qwen4-35B-A3B |
| --- | --- |
| Requests | Up to `MAX_SEQS` at once (default 4 for Qwen4, 1–32); prompts take turns on the GPU (a prefill chunk each, as with Qwen3.8-27B); requests in decode advance together in one batched speculative step (`BATCH_DECODE=1`, the default: each request's tokens and logprobs are the same as alone). The experts each request routes to differ, so the MoE reads grow with the requests: a step of 4 takes 14.2 ms against 6.3 ms for one (DFlash 2), about 1.8x the aggregate of requests taking turns (MTP D = 3: 11.8 against 5.4 ms, 1.8x), and a step of 8 takes 25.3 ms (MTP 19.5 ms). The DFlash 2 depth of a batched step falls with the lanes (`QWEN4_SPEC_ADAPT`): the full depth up to 3, 4 at 4, 3 up to 8, 2 up to 16 and 1 beyond. With `SPEC=none` the requests in decode also advance in one batched step (one row each, the recurrent states updated in place). In-process (RTX 5090 at 400 W, FP8 KV, greedy): 1,213 / 1,678 / 2,118 tok/s with DFlash 2 and 1,310 / 1,909 / 2,598 with `SPEC=none` at 8 / 16 / 32 requests. Each request beyond the first has an 88 MiB parking area for its recurrent state (with the vision tower on 32 GB and the defaults, `MAX_SEQS=8` fits a context of 243,712 tokens); the KV cache is paged (64 tokens a page) and shared by all requests |
| Prefix cache | As Qwen3.8-27B's (`STATE_HOST_CACHE`, `CHECKPOINT_INTERVAL`): checkpoints inside a prompt and after each request, their KV pages shared by reference. A checkpoint is 88 MiB of host memory, so the default 4 GiB holds 46 |
| Context | `MAX_TOKENS`, lowered to what the free VRAM holds (`MAX_TOKENS_FIT=1`), shared by the requests running at once. On a 32 GB card with `VISION=host` and the defaults (FP8 KV, FP8 indexer keys, DFlash 2 alone) the full 262,144 tokens with `MAX_SEQS=4` and 243,712 with `MAX_SEQS=8`; with FP16 KV (`fp16`) 148,480. The KV cache is `KV_DTYPE` (default `fp8`; see `KV_DTYPE` in [Serving](#serving)); per token and attention layer it holds K and V (2 KV heads of 256) and the sparse attention's indexer keys (`QWEN4_IDX_DTYPE`: 192 bytes as FP8, 640 as FP32), 1,216 bytes with FP8 KV. MTP adds a layer: with `QWEN4_SPEC=mtp:D` 235,520 tokens |
| Speculative decoding | The drafter `QWEN4_SPEC` names is loaded alone (default `dflash:7`, DFlash 2; `mtp:3` suits prose, and makes the download take the MTP GGUF), none with `SPEC=none`. The other drafter's VRAM goes to the KV: with both loaded (FP32 indexer keys) the context was 126,976 tokens, with DFlash 2 alone 199,680 |
| Sampling | Greedy or sampled (lossless with the drafts; a seed gives the same tokens with or without drafts and in any batch), top-k / top-p / min-p, presence / frequency penalties, `logit_bias`, `min_tokens`, `ignore_eos`, logprobs, stop strings, `tool_choice` |
| Structured output | `response_format`, `structured_outputs`, the Responses / Anthropic formats (the grammar masks every verify row, as with Qwen3.8-27B) |
| `reasoning_effort` | `xhigh`, `high` (the default), `low`, `off` / `none` (no reasoning); `medium` is `high` |
| Images and videos | The vision tower of unsloth's `mmproj-BF16.gguf` (`VISION`, `IMAGE_MAX_PIXELS`, `IMAGE_TOKENS` as with Qwen3.8-27B; its workspace, 0.4 GiB for 4 MP images, is not shared with the prefill's buffers) |

Tests that need the weights: `scripts/qwen4_test.py` checks the engine (speculative steps against plain decoding,
logprobs, penalties, logit bias, stops, grammar masks, parked sequences, checkpoints and batched steps, each against
the same sequence run another way); against a running server, `scripts/api_test.py`, `scripts/vision_api_test.py`
and `scripts/concurrency_api_test.py` (second turns after other requests, images and text at once).

## Muse Glimmer 1.5 30B

Muse Glimmer 1.5 30B (meta-models' NVFP4 checkpoint, 15.7 GB on the GPU) has its own engine library
(`libglimmer.so`): `WEIGHTS=glimmer` (or the profile `muse-glimmer-30b`) serves the tested revision.

```bash
scripts/download-weights.sh --weights glimmer   # the checkpoint and its DFlash 2 drafter, into ./hf
QJET_PROFILE=muse-glimmer-30b docker compose up -d serve
```

Of its 52 layers, 13 attend to the whole context (their KV is the paged pool the prefix cache shares, `KV_DTYPE`) and
39 to the last 2,048 tokens (BF16, only that window per request), so the KV is about 6.5 KiB per token with FP8 (the
default; 13 with BF16, 3.7 with NVFP4): the native 1,048,576-token context with 8 requests at once and the drafter on a
32 GB card (a pool of 1.59M tokens the requests share). FP8 is the default for its accuracy (KL to the reference
0.0367; BF16 0.0364, NVFP4 0.0400) at the same decode speed; BF16 does not hold 1M (262K it does). A needle test
finds 24 of 24 needles at 119K, 477K and 931K tokens (the 931K prompt: 427 s with the FP8 attention below, 765 s
without). A prefix-cache checkpoint keeps its global KV pages in the
pool and copies the sliding window (80 MiB) and the drafter's context (40 MiB) to pinned host memory
(`STATE_HOST_CACHE`).
Speculative decoding (`SPEC`, on when the drafter is downloaded) uses meta-models' DFlash 2 drafter
(`Muse-Glimmer-1.5-30B-NVFP4-assistant`, 5 layers, NVFP4 W4A16, 1.8 GB): each step drafts 15 tokens in one pass over
the drafter's context (the target's layers 1, 13, 25, 37 and 49 of the last 2,048 positions) and the target verifies
them in one forward of 16 rows; every row's token is drawn with its position's key, so the output is the same as
without the drafter (greedy and sampled). One request, in-process, 256 tokens (RTX 5090 at 400 W): 2.9–6.9 tokens per
step greedy and 2.4–5.2 at temperature 1.0 (Japanese prose, English story, Python, arithmetic, C++ with Japanese
comments), 161–382 tokens/s greedy (a step of 16 rows: 18 ms). Without the drafter, one token per step: 77 tokens/s at a 1K context, 73 at 16K,
68 at 60K (decode attention splits each row's keys over 64 blocks). Prefill (FP8 KV, with the drafter; the W4A4 projections, `GLIMMER_PREFILL_W4A4`): 12,600 tokens/s for a 10K prompt, 11,200 for 40K (in-process); through the server 11,700 / 12,200 / 11,000 / 9,500 for 2.6K / 10K / 40K / 80K prompts (W4A16 projections: 8,000 for 10K). A request with grammar masks
is drafted first, then each verify row is masked by the grammar after the drafts before it (the same tokens as
without the drafter; 91 / 117 tokens/s greedy / sampled on a JSON answer, 77 one token at a time). Requests with
logprobs, logit bias or penalties decode one token per step.
The chat API takes the model's message format: the reasoning (`reasoning_content`), text for the user, and tool calls
(`<atem:function_calls>`, one per message, parallel calls as consecutive messages); `reasoning_effort` is `low`,
`medium`, `high` or `xhigh` (the template's default). The template has no thinking switch: thinking off
(`enable_thinking: false`, `reasoning_effort: "none"`) renders an empty reasoning message, so the model answers or calls
a tool at once; the server renders the history's assistant turns with the same empty reasoning, so a conversation's
next turn reuses the cached outputs. The sampling defaults are the checkpoint's (temperature 1.0, top_p
0.95, top_k 64).
Images (`VISION=host` by default): the server resizes them as the checkpoint's processor does (the patch grid closest to
the image's aspect ratio with at most 4,096 tokens, Lanczos) and expands the template's `<|patch|>` to
`<|image_start|>`, a token per 28 x 28 pixels and `<|image_end|>` (as transformers' and vLLM's processors). The vision
tower (50 layers, window attention with a full-attention layer every fourth) runs its MXFP8 / NVFP4 matrices widened
to BF16 per layer, the residual stream in FP32: a 1036x1036 image (1,369 tokens) takes 175 ms, 616x392 (308) 40 ms.
Its embeddings are closer to an FP32 run of the tower than transformers' BF16 modules are (relative error 0.13 against
0.16), and with the same prompt the answers match SGLang's up to near-ties (log-probabilities within 0.05 on average).
`scripts/vision_quality.py`: 69 of 70.
Videos as vLLM's and SGLang's Muse Glimmer processors: 2 frames per second (at most `VIDEO_MAX_FRAMES`, the
checkpoint's 600), each frame resized (Lanczos, on the GPU after NVDEC) to at most 256 tokens of 56 x 56 pixels, a pair
of frames through the tower as one temporal patch and its output averaged over 2 x 2 patches (the checkpoint's
`video_compression_ratio` 4) before the fold: `<|vid_start|>`, then per pair `Time: 1.0s` and its tokens,
`<|vid_frame_separator|>` between pairs, `<|vid_end|>`. A 1080p video takes 252 tokens per second and 123 ms of the
tower per second (300 s, the most frames: 75,600 tokens, 37 s). The prompts are SGLang's to the token, the answers
the same up to near-ties.

The requests decoding at once (`MAX_SEQS`, 8) run batched steps: one forward over every request's verify rows (each
reads its own positions and pages), each row computed as in a step of its request alone, so the tokens are the same as
one at a time (greedy and sampled). A drafted request verifies `GLIMMER_LANE_ROWS` rows (4; 16 in all at least: 8
each with 2 requests), a masked one too (drafted before its masks are written); requests with penalties, logit bias
or logprobs verify their last token alone.
With the server (RTX 5090 at 400 W, 1,024 tokens per stream, `scripts/bench_concurrent.py`): 288 / 198 tokens/s with
one request (reasoning / code), 672 / 595 in all with 4, 981 / 888 with 8.

## NemoChonk Nano 95B A7B

NemoChonk Nano 95B A7B (Mistral 5 Nano, preview) has its own engine library (`libnemochonk.so`). `WEIGHTS=nemochonk` (or
the profile `nemochonk-nano`) serves Mistral's release, 63 GB: the routed experts in MXFP4, the other matrices in FP8.
A GGUF of the model is named like any (`ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF:IQ3_XXS`; also those in
several files), with its images' tower from the repository's `mmproj*.gguf`. Images as mistral_common 2.0 prepares them (at
most 1540 pixels a side, a token per 28 x 28 pixels and one per line); no videos.

```bash
scripts/download-weights.sh --weights nemochonk
QJET_PROFILE=nemochonk-nano docker compose up -d serve
```

The model is larger than the card, so the routed experts (45 GiB in MXFP4) are split: as many as fit stay in VRAM, the
others in pinned host memory, where the CPU computes them in decode steps (a GGUF's the GPU reads over PCIe;
`NEMOCHONK_VRAM_MARGIN_GIB`, `NEMOCHONK_EXPERTS_VRAM_GIB`). The experts used most move into VRAM as the server runs
(`NEMOCHONK_ADAPT`). With a 32 GB card the release needs about 28 GB of free host RAM; under WSL2, which takes half of the
PC's memory by default, raise `memory` in `.wslconfig` when the engine says it is short. A longer context (`MAX_TOKENS`, up to
1,048,576; 131,072 by default), more requests and longer prompt chunks take VRAM from the experts: where host RAM is short
of them, the engine shortens the chunks (its log says so), which slows long prompts. The vision tower (`VISION=disk`, the default) stays on the disk and is read when an
image comes.

The KV cache is FP8 as the release is trained (`KV_DTYPE=fp8`), or `fp8k_nvfp4v` or `nvfp4`, which take 17% and 35% less
VRAM and leave it to the experts. That matters for long contexts: 2 GiB at 1M tokens, 0.3 GiB at 128K. Decoding is no
faster for it, but less host RAM is needed, and a PC short of it can keep longer prompt passes ([measured](benchmarks.md#nemochonk-nano-kv-cache-types)).

Speculative decoding (`SPEC=mtp`, the default) drafts up to 3 tokens per step with the checkpoint's MTP block, for a single
request no more than their probabilities promise; a single request's steps also continue tables, counters and copied text
by up to 31 tokens (`NEMOCHONK_LOOKUP`). Up to 8 requests decode in one batched step, each with its own drafts. Every row's token is drawn with its position's key, so
drafts and other requests do not change what is sampled. Requests with penalties, logit bias or logprobs decode one
token per step.

### What fits

The configurator and the stats page say before a load whether the model runs on this PC: how many of its experts stay
in VRAM, how many go to host RAM, the free host RAM that takes and the decode speed (`frontend/moe_plan.py`, from the
sizes in `frontend/models/nemochonk.toml`, or a GGUF's header; within 0.2 GiB of the engine's log in the six settings
it was checked with). With 32 GB of VRAM, 8 requests at once and enough RAM for the longest prompt passes:

| Weights | Context | Experts in host RAM | Free host RAM | Decode, one conversation (tok/s) |
| --- | ---: | ---: | ---: | ---: |
| `nemochonk` | 128K | 24.6 GiB | 30 GiB | 314 |
| `nemochonk` | 256K | 25.4 GiB | 30 GiB | 310 |
| `nemochonk` | 1M | 29.6 GiB | 35 GiB | 269 |
| GGUF `IQ3_XXS` | 128K | 8.6 GiB | 13 GiB | 142 |
| GGUF `IQ3_XXS` | 1M | 13.6 GiB | 18 GiB | 111 |

The release also runs with about 1 GiB less, in shorter prompt passes (a WSL2 of 32 GB). The speeds were measured on one
PC (an RTX 5090 at 400 W, a Core Ultra 9 285K).

What counts as the PC's RAM, and what the messages suggest, depends on where the server runs:

| Where | The RAM that counts | When it is short |
| --- | --- | --- |
| Linux | All of it, less about 2 GiB for the system | Close programs, a smaller GGUF, a shorter context |
| WSL2 (Docker Desktop too) | What WSL2 gets, by default half of the PC's, less about 2 GiB | The same (programs in WSL2), or raise `memory` in `.wslconfig` |
| Windows package | All of it, less about 5 GiB; the GPU can read at most half of the RAM ("Shared GPU memory" in the Task Manager), so the release needs a PC with 64 GB | Close programs, a smaller GGUF, a shorter context |

On a PC with too little RAM for the release the first run of the
configurator starts with a GGUF that fits. A load that finds too little memory says so in the log, on the stats page,
at `/health` and in the answer to requests (503), with what to change.

The server renders prompts with its own template of the release's format (`reference/qwen27b/templates/nemochonk.jinja`).
`reasoning_effort` is `low`, `high` (the default) or `max`; thinking off (`enable_thinking: false`) is `low`, whose
reasoning is not returned. The sampling defaults are the release's (temperature 1.0, top_p 1.0, min_p 0.005).

## Windows package

The package is portable: what it writes stays in its folder (the one with `qjet-tray.exe`), so it needs a folder
you can write to, not Program Files. The exception is the start at logon, a value in the registry, only if you tick it.

| Path in the folder | What |
| --- | --- |
| `qjet.toml` | Your settings (below); the package does not ship one, so an update does not touch it |
| `profiles\` | Your profiles, one file each ([Settings files and profiles](#settings-files-and-profiles)); an update does not touch it |
| `huggingface\` | The weights, 23 GB (`server.hf_home`; Qwen4-35B-A3B 37.9 GB) |
| `logs\` | The tray app's `server.log`, and one older file, `server.1.log`: a new one at each start of the server and beyond 16 MiB |
| `python\`, `app\` (with `q27.dll`, `qwen4.dll` and `package.toml`), `qjet-tray.exe`, `start.cmd`, `qjet.example.toml`, `LICENSE` | The package; an update replaces them |

### Settings

The settings are those of [Settings files and profiles](#settings-files-and-profiles), in `qjet.toml` next to the
program: the tray app's configurator writes it (the first run asks for the models folder and the model), or copy
`qjet.example.toml` to `qjet.toml`. The running server follows
the file ([How settings work](#how-settings-work)); the log says which settings the environment overrides. The stats
page writes its changes into the file too. Both write only what you changed (also a value equal to the default, which
then stays when a later version changes the default): the server's settings under `[server]`, the others into the
chosen profile if it is one of yours (a shipped one is copied to `profiles\NAME-custom.toml` first, which becomes the
chosen profile). Comments and other lines stay.

Under `qjet.toml` are the package's defaults, `app\package.toml`: the profile `qwen3.8-27b`, `server.host`
`127.0.0.1`, `server.hf_home` `huggingface`, and for the tray app (`QJET_LAUNCHER=tray`, which it sets)
`engine_autostart = false` and `idle_unload_s = 1800`.

`update.cmd` rewrites the settings of older packages (`app\frontend\migrate_config.py`): a `settings.ini` (before
v0.11.0) becomes `qjet.toml`, its variables going to `[server]` and to a profile `custom` (the shipped profile of its
model with its values), and the `[profiles.NAME]` tables of v0.11.0 become files in `profiles\` ([Settings files and
profiles](#settings-files-and-profiles)). `settings.ini` is not read. After an update by hand, run
`python\python.exe app\frontend\migrate_config.py --config qjet.toml --legacy settings.ini` in the folder.

`server.hf_home` is the exception to the order: a `HF_HOME` of the environment is not used, so that a variable of the
whole PC does not move the weights out of the folder. To share an existing cache, write it in `qjet.toml` in full, for
example the one earlier versions downloaded to:

```toml
profile = "qwen4-35b"

[server]
hf_home = 'C:\Users\me\.cache\huggingface'
port = 8001
```

Windows limits most paths to 260 characters and the weights' are about 140 below the folder: keep the folder's path under
about 110, or `server.hf_home` elsewhere.

| Variable | Default | Meaning |
| --- | --- | --- |
| `OPEN_UI` | 1 | `start.cmd`: 1 opens the web UI in the browser at the start, 0 does not (`server.open_ui`) |
| `HF_TOKEN` | (none) | Sent with the downloads if set (needed for gated repositories; otherwise it only raises the rate limit) |
| `QJET_LAUNCHER` | `start` (`start.cmd`), `tray` (the tray app) | Which table `[launcher.NAME]` of `app\package.toml` adds its defaults |

### Tray app

`qjet-tray.exe` runs the server without a console, in a job object, so that the server and the engine end with the
app, even if the app is killed. A second start of the app does nothing. If another server answers on the port, the
app reports it and does not start one. It does not download weights and keeps no settings of its own: its
**Settings...** and **Models...** open the [configurator](#configurator). The first start (no `qjet.toml` yet) opens
the configurator's first run instead of starting the server, and starts the server when the configurator has
written `qjet.toml`. When the server stops to start again with new settings (exit code 75), the app starts it again.
Its icon and menu also say when the settings files are not applied (an error), wait for files, or wait for the
running requests (the server's `state\qjet.state.json`).

Its defaults differ from `start.cmd`: `engine_autostart = false` and `idle_unload_s = 1800`, so the service is up from the
start but holds VRAM only between the first request and 30 minutes after the last one ([Unloading when idle](#unloading-when-idle)).

The output goes to the log (the menu's **Show log**, which also works when the server did not start). **Start at
logon** is the value `qjet` under `HKCU\Software\Microsoft\Windows\CurrentVersion\Run`; the app corrects its
path if the folder moved.

### Configurator

`frontend/configurator.py` is a page for the settings and the models, separate from the server, so it works while the
server is stopped or failing. The tray app opens it in an Edge app window; on Linux `scripts/configurator.sh` runs it
in the serving image (the estimates of the context and the memory come from the engine library, which is in the image
and the Windows package only; the code is the checkout's, the settings `config/` and the weights `hf/`, seen as
`/config` and `/hf`) and opens it in the browser (`--no-open`: the address only). `python frontend/configurator.py
--open` runs it with any Python 3.11 or later, without the estimates. It listens on `127.0.0.1` on a free port, and the address it opens carries
a token that every request must send, so other pages in the browser cannot use it. It writes only `qjet.toml` and
`profiles\`, and only when they are still as it read them; the server then applies the change
([How settings work](#how-settings-work)).

- **Get started** (the first run): the folder for the models (folders that already have some come first; WSL links that
  Windows cannot read are named, with the `--fix-links` command), the model (none is chosen beforehand; the ones in the folder are marked, each with its speed; the
  download size and an estimate of the context it leaves), its settings (context, requests at once, images, quality,
  and the model's own settings), other checkpoints (in the folder, a list known to work, and a search of Hugging Face
  that checks a checkpoint's headers only: whether it runs, its size, whether its tokenizer and chat template are the
  model's, and for a GGUF repository its quantizations with their sizes, each one's header read on request:
  `scripts/download_weights.py --check [--all-quants] --weights ...` from the command line), the download (it goes on if the window closes), then the address, port
  and API key, and **Start**.
- **Settings**: the preset in use or another one, the same choices, the server's settings, and every setting with where
  its value comes from (a setting an environment variable fixes, of the configurator or of the running server, says
  so). The choices this PC or these weights cannot take are off, with the reason (Qwen3.8-27B's context is at most
  262,144 tokens; Qwen4-35B-A3B's 1M keeps the KV cache in host RAM, sized from the KV's bytes per token: 12 GiB in
  FP8, and a PC with too little RAM cannot take it; NemoChonk Nano's contexts say how many of its experts they move to
  host RAM). While the server has a model loaded, the estimate is for the VRAM it frees. **Apply** says first what it takes (at once, an engine restart, a server restart). A change
  that needs files (another checkpoint, a draft model, the vision tower) downloads them first, and the server keeps
  its settings meanwhile. A value set in the file that none of the choices has shows as **Custom** and stays when
  another choice changes. Changes to the files while the page is open (the stats page, an editor) show at once; with
  changes of its own not applied yet, the page says so, and **Apply** does not overwrite the files. **Try it** sends
  three short requests to the running server and shows whether the answer comes out apart from the reasoning with no
  control tokens left in it, the decode speed, and the tokens a step of speculative decoding (from the responses' `timings`);
  below 1.5 it suggests **Speculative decoding: none**, and a broken split points at the checkpoint's template.
- **Models**: every model's checkpoints, which are in the folder, and their downloads. **Use** opens Settings with the
  model's preset and that checkpoint (Apply saves it as a preset of yours). **Remove** says first what it deletes
  (the repository's folder, or one quantization's files of a GGUF repository that holds others; the draft model
  stays) and which presets use it; the checkpoint of the preset in use is not removed.

### Updating

From v0.3.1, run `update.cmd` in the package's folder. It downloads the latest release's zip (an interrupted download
resumes when run again), checks its SHA-256 (the `update.cmd` of v0.6.2 and later stops when it cannot get the
SHA-256, instead of installing an unchecked zip), quits the tray app of this folder, replaces `python\`, `app\` and the
files next to them, and starts the tray app again if it was running. `qjet.toml`, the weights and the log stay. If a
step fails, the old version is put back. A server started with `start.cmd` has to be closed by hand.

| Command | |
| --- | --- |
| `update.cmd` | The latest release (nothing to do when `app\VERSION` already has its version) |
| `update.cmd -Check` | Only show the installed version and the latest release's |
| `update.cmd -Tag v0.3.1` | That release, also an older one |
| `update.cmd -Force` | Install again when the version is the same |
| `update.cmd -Zip <file>` | A zip already downloaded (not checked against a SHA-256) |

By hand (and from v0.3.0, which has no `update.cmd`): quit the tray app, delete `python\` and `app\` (files of the old
version must not stay among the new ones), and unzip the new package over the folder (the zip's name has the version,
the folder in it does not).

From v0.10.0 the package is named QJet: the zip is `qjet-<version>-windows-x64.zip`, the folder in it `qjet-windows-x64`
and the tray app `qjet-tray.exe` (before, `qwen3-27b-5090-...` and `qwen3-27b-tray.exe`). `update.cmd` of v0.3.1 and
later updates to it like to any release; the folder keeps its name, the old `qwen3-27b-tray.exe` is moved away with the
replaced files, and the tray app moves a ticked **Start at logon** to its new name at its first start. By hand, unzip
the new folder over the old one's contents (the folder in the zip has the new name), or move `settings.ini` (or `qjet.toml` and `profiles\`),
`huggingface\` and `logs\` into the new folder, so the weights are not downloaded again; then delete `qwen3-27b-tray.exe`
and start `qjet-tray.exe`.

## Development switches

All default to the faster setting. Except those marked static, they can be switched within one process with
`Engine.configure()` (`bench_spec.py --ab`).

| Variable | Meaning |
| --- | --- |
| `Q27_PROFILE=1` | GPU time per operation, also inside CUDA graphs (`Engine.profile_dump()`) |
| `Q27_GGUF=/path/model.gguf` | Experimental (static; `WEIGHTS` of a GGUF does not need it): take the text model's weights from a GGUF file of Qwen3.8-27B (llama.cpp's `qwen35` export, e.g. unsloth's `UD-Q4_K_XL`; block types Q4_0, Q4_1, Q8_0, Q2_K to Q6_K, IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS) instead of the model directory, whose `config.json`, `generation_config.json` and vision tower are still used. The GEMMs run on the blocks as they are, with q8_1 activations as llama.cpp's. With a draft model, an NVFP4 copy of the GGUF's `lm_head` is made at load for it (with the draft vocabulary, in load-time scratch only) |
| `QWEN4_PLE_TABLE=/path/table.gguf` | (`libqwen4.so`, Qwen4-35B-A3B from a GGUF): the GGUF file of the n-gram embedding table (`per_layer_token_embd`, IQ4_NL, Q5_1 or Q8_0), read from the file or kept in pinned host memory (`QWEN4_PLE_IO`). Default: the second file of the split model next to the first (`*-00002-of-00002.gguf`) |
| `QWEN4_ROUTE_STATS=/path/file.jsonl` | `libqwen4.so`: count the routing of every MoE layer (assignments per expert, decode and verify apart from prefill, and the distinct experts a forward reads per number of rows); a JSON line is appended at every `reset()` and at exit. For calibrating the experts' placement (`QWEN4_EXPERTS_RAM_GIB`) |
| `QWEN4_PLE_CACHE_ROWS=1048576` | `libqwen4.so` with `QWEN4_PLE_IO=ssd`: slots of the row cache (direct-mapped by row id, 76 bytes a slot, rounded down to a power of 2; 0: none). It keeps rows that recur (a repeated bigram or trigram) and the rows read ahead for a prompt's next chunks |
| `QWEN4_PLE_ANCHORS=1` | `libqwen4.so` with `QWEN4_PLE_IO=ssd`: batched steps read the next step's n-gram rows ahead: once the sampler has chosen each request's new token, its rows (from that token and the two before it) go to the row cache while the GPU commits the step. The GPU still requests the rows it uses, so a wrong guess only costs a read. `0`: off. No effect with the table in RAM or without the row cache. RTX 5090 at 400 W, WSL2, in-process, FP8 KV, greedy, mean of 3 rounds: MTP 8 / 16 / 32 requests +4.0 / +2.8 / +2.4% tokens/s, DFlash 2 +0.3..+1.4%; outputs identical |
| `Q27_NO_GRAPH=1` / `QJET_NO_PDL=1` / `Q27_NO_SKINNY=1` | Disable CUDA graphs / programmatic dependent launch / the skinny GEMMs |
| `QWEN4_NO_GRAPH=1` | `libqwen4.so`: run single-token steps, speculative verify blocks, their commits and the drafts without CUDA graphs |
| `QWEN4_ADAPTIVE_D=1` | `libqwen4.so`: batched DFlash 2 steps of four or more requests draft fewer tokens per request: at most 4 with four requests, 3 with five or more (up to three requests draft as alone; the drafter's depth, `QWEN4_SPEC`, caps these). Verifying 7 drafts per request then mostly spends the MoE and the lm_head on positions that are rarely accepted. `0`: every request drafts as alone. The outputs are the same either way, greedy and sampled (the sampled draws are keyed by the seed and the position). The depths are the fastest of a sweep (RTX 5090 at 400 W, WSL2, in-process DFlash 2 steps of chat, code, prose and structured output, FP8 KV): 8 requests 1,150 → 1,403 tokens/s greedy (depth 7 → 3), 4 requests 1,216 → 1,247 (7 → 4), sampled 1,099 → 1,303; two requests at depth 4 would be 11% slower than at 7 |
| `QWEN4_SPEC_ADAPT=1` | `libqwen4.so`: a single sequence's DFlash 2 steps choose their depth (0..the `QWEN4_SPEC` depth) step by step: the depth with the most expected tokens per millisecond, from a running estimate of how often each draft position is accepted (every draft is compared with the tokens the step outputs, also those past the depth) and a table of step times corrected online. Depth 0 is a plain step; every fourth of those still drafts, to keep the estimate current. The outputs are the same tokens as at any fixed depth (greedy and sampled). `0`: the fixed depth. Measured (RTX 5090 at 400 W, WSL2, 8 prompts, 512 tokens, greedy and t=0.6, in-process): 1.13x the tokens/s of depth 7 (geometric mean), from 0.97x (structured output, where depth 7 is already best) to 1.39x (Japanese prose); 1.05x depth 3; within 1% of the best fixed depth per prompt. With experts in host memory (`QWEN4_EXPERTS_RAM_GIB`) the step time also counts their reads: per step, the time above the table is fitted as a constant plus a cost per expert the step read from RAM (counted on the GPU, about 0.06 ms with the swaps beside the steps), and a depth's estimate adds that cost times the RAM experts read per verify row (a running average; deeper verifies reach more of them). With 8 GiB in RAM: 0.96x the best fixed depth per prompt (a constant correction alone: 0.92x; code 1.13–1.27x faster than with it); 4 GiB 0.99x. `QWEN4_ADAPT_LOG=1` prints the chosen depths and accepted lengths of each request at the next `spec_begin` (and the fitted constant, cost per RAM expert and RAM experts per row) |
| `QWEN4_SPEC_EXTEND=24` | `libqwen4.so`: lookup extension for a single decoding sequence's drafted steps (`0`: off), as Qwen3.8-27B's `Q27_SPEC_EXTEND`: up to `N` verify rows after the drafts (32 rows in all), holding the continuation of the latest earlier occurrence (at least 3 tokens long) of the tokens that end at the step's first token, past the drafts' positions, so a step can accept up to 32 tokens when the output copies the context. It starts on a match of 8 tokens or more after a step that accepted all its rows, goes on while the steps do and the match holds, and pauses for 2, 4, .. 64 steps after an extended step that took fewer than 2 continuation tokens. An extended step has at most 8 continuation rows at first, twice as many after a step that accepted all of them, and 8 again after one that did not (rows are dear on the MoE: partial hits on 24 rows cost JSON output about 1.5%). Verify blocks of more than 16 rows compute every row as a decode step does, so the verify stays a chain with the same tokens as without the extension (greedy and sampled). Grammar-masked requests, requests with logprobs and batched steps do not use it. Measured (RTX 5090 at 400 W, WSL2, DFlash 2 with `QWEN4_SPEC_ADAPT`, in-process): a file rewrite (`bench_spec.py` edit prompt, 974 tokens) x1.58 / x1.47 tokens/s greedy / t=0.6 (7.4 -> 17.1 / 15.0 tokens per step; 8 rows at most: x1.30), x1.33 / x1.12 with 8 GiB of experts in RAM; code, JSON, structured output, prose, Japanese and a conversation within -1..+3% |
| `QWEN4_EXPERTS_SWAP_ASYNC=1` | `libqwen4.so` with `QWEN4_EXPERTS_RAM_GIB` and `QWEN4_EXPERTS_ADAPT` (default `1`; not with `QWEN4_EXPERTS_LEND`): the swaps copy beside the steps on their own stream instead of before the next step: a layer's hot expert goes from host memory into a spare VRAM slot of the layer (one an expert's size per layer, 80 MiB in all), the table points there once it is copied, then the cold expert goes into the hot one's host memory, and its VRAM slot becomes the spare; one swap per layer at a time, and the steps never wait for a copy (the outputs are identical). `0`: the copies before the next step (an expert's swap cost the step about 0.4 ms). A request's speculative steps also copy the routing counts as each step ends and choose and issue the swaps while the next step runs (the counts come from the routing kernel itself). RTX 5090 at 400 W, WSL2, DFlash 2, one request, 16 runs (geometric mean) against the copies before the next step: 8 GiB in RAM 1.12x tokens/s with the adaptive depth (code and conversation 1.19–1.34x), 1.06–1.08x at fixed depths; 4 GiB 1.04–1.05x |
| `QWEN4_MOE_Q5_STAGE=1` | `libqwen4.so`: the grouped routed-expert gate / up projection of Q5_K weights (2048 inputs, 512 outputs) stages the activations in shared memory, at one block per SM instead of two. `0`: off. Outputs identical |
| `QWEN4_MOE_Q6_SMALL=1` | `libqwen4.so`: the grouped routed-expert down projection of Q6_K weights (512 inputs, 2048 outputs) runs four warps per block instead of eight, with the same reduction order. `0`: off. Outputs identical. With `QWEN4_MOE_Q5_STAGE` (RTX 5090 at 400 W, WSL2, in-process, FP8 KV, greedy, mean of 3 rounds): DFlash 2 8 / 16 / 32 requests +1.7 / +2.0 / +1.7% tokens/s, MTP 16 / 32 +2.9 / +1.2% |
| `QWEN4_MOE_GRP_MIN=16` | `libqwen4.so`: a decode or verify forward of at least this many rows runs the routed experts as grouped small tiles (up to 4 rows of one expert per CTA: each weight chunk decoded once for the tile, gate / up / SiLU / quantization fused) instead of one CTA per assignment. The same arithmetic per row: outputs identical |
| `QWEN4_SH_GRP_MIN=8` | `libqwen4.so`: from this many rows the shared expert runs through the same grouped small tiles (tiles of 4 rows); `0`: never. Outputs identical |
| `QWEN4_QSA_WARP_LOAD=1` | `libqwen4.so`: with NVFP4 KV and more than 2,048 tokens of context, each warp of the split attention reads the K and V rows of its cells itself, without a barrier in between; `0`: the block resolves the cells first. Outputs identical |
| `QWEN4_QSA_SCORE_BLOCKS=64` | `libqwen4.so`: blocks per row that score the attention groups in a decode or verify step of 16 or more rows; each goes on through the later groups. `0`: one block per 64 groups of the whole KV pool, most of them idle with a large pool. Outputs identical. With `QWEN4_QSA_WARP_LOAD`, on against both off (RTX 5090 at 400 W, WSL2, in-process, NVFP4 KV, two rounds): 32 requests of 4K in a 1M-token pool +11.5% tokens/s, 32 of 8K in 295K +4.5% (both MTP) |
| `QWEN4_FUSE_GDN_COMMIT=1` | `libqwen4.so` batched decode (`MAX_SEQS > 1`): defers the previous step's GDN SSM commit and folds it into the next batched verify's `gdn_recurrent_lanes_fused` via a device descriptor (`GdnPrev`), cutting per-step GDN SSM HBM traffic by one-third with bit-identical outputs. `0`: run the separate `gdn_recurrent_commit_lanes` kernel |
| `GLIMMER_GEMV=2` | `libglimmer.so`: decode, verify and batched forwards multiply the W4A16 weights (attention projections, `lm_head`) as NVFP4 directly on tensor cores (each output's arithmetic is the same whatever the rows beside it); `1`: the same on CUDA cores (a 16-row verify step 32 ms instead of 20); `0`: dequantize them to BF16 and run the GEMM, as prefill does |
| `GLIMMER_ATTN_DEC=1` | `libglimmer.so`: decode, verify and batched forwards split each row's keys over 64 blocks (a fixed split by the row's own position, so a row's result does not depend on the rows beside it) and merge them; `0`, for testing: the prefill attention kernel (one block per 4 rows and KV head: 25.6 / 6.6 / 2.4 tokens/s at 1K / 16K / 60K against 76.7 / 73.2 / 67.5) |
| `GLIMMER_DEC_TC=1` | `libglimmer.so`: the split decode attention (`GLIMMER_ATTN_DEC=1`) on tensor cores: a warp per row with its 16 query heads of a KV head as the MMA's rows, the keys staged once for 4 rows, Q and P rounded to BF16 as in prefill (the same splits and 32-key tiles, so a row's result still does not depend on the rows beside it; a tree verify's rows gather their path's keys). `0`: the FP32 CUDA-core kernel (the earlier numerics). Measured (RTX 5090 at 400 W, in-process, FP8 KV, a 16-node tree step): 15.6 / 19.1 / 24.3 / 32.2 ms at a 0.6K / 8K / 32K / 64K context against 14.8 / 15.5 / 16.3 / 17.3 on tensor cores; plain decode 12.2 -> 12.0 ms a token; decode-tail KL to SGLang 0.0390 against 0.0385, top-1 93.0% against 92.3%; tokens a step the same (36 sampled runs) |
| `GLIMMER_FUSE_NORM=1` | `libglimmer.so`, decode and verify forwards: a layer's post-attention / post-MLP norm and residual add run in one kernel with the next norm (and the MLP input's NVFP4 quantization), the same values as separate kernels; `0`, for testing: separate kernels. A tree step 16.4 -> 15.7 ms, plain decode 13.0 -> 12.3 ms a token |
| `GLIMMER_PREFILL_FA=1` | `libglimmer.so`: prefill chunks run flash attention on tensor cores (BF16 MMAs; FP8 / NVFP4 KV converted to BF16 in shared memory, exact); `0`, for testing: the CUDA-core kernel (prefill at a 60K context: 1,166 tokens/s against 6,046; KL to SGLang 0.0380 against 0.0364) |
| `GLIMMER_ATTN_FP8=1` | `libglimmer.so`, KV types `fp8` and `fp8k_nvfp4v`: the prefill attention's Q K^T and P V on FP8 MMAs (Q in E4M3 with a scale per row, the cache's keys and values as they are, NVFP4 values rounded to E4M3, P as E4M3); `0`: the keys and values converted to BF16 MMAs, exact. Prefill at a 120K context 6,030 tokens/s against 4,710 (60K: 6,950 against 6,000); KL to SGLang 0.0373 against 0.0367 |
| `GLIMMER_PREFILL_W4A4=1` | `libglimmer.so`: prefill chunks (more than 16 rows) multiply the attention projections (q\|k\|v\|gate, o; W4A16 in the checkpoint) as W4A4: the activations quantized to NVFP4 with a global scale per row (amax / (6 x 448)), the weights' block scales swizzled per use, the NVFP4 GEMM with the row scales in its epilogue; decode and verify keep the W4A16 GEMVs. `0`: the weights dequantized to BF16 for a BF16 GEMM (the earlier path). A row's result does not depend on the chunk. Measured (RTX 5090 at 400 W, in-process, FP8 KV): a 10K prompt 8,500 -> 12,000 tokens/s with `GLIMMER_PREFILL_X2=1`; KL to SGLang over the golden prompts 0.0373 -> 0.0424 |
| `GLIMMER_PREFILL_X2=1` | `libglimmer.so` with `GLIMMER_PREFILL_W4A4=1`: which projections quantize their activations in two NVFP4 terms (the second the quantization of what the first left, same row scale; two GEMMs, the second accumulating): `0` none, `1` the o projection, `2` both. KL to SGLang 0.0538 / 0.0424 / 0.0371 (W4A16: 0.0373) at a 10K prompt's 12,500 / 12,000 / 10,900 tokens/s. The o projection is the sensitive one; two terms on a subset of the layers (the global ones, the sliding ones, the first and last eight) gave 0.045–0.051 |
| `GLIMMER_PREFILL_SWA_FP8=1` | `libglimmer.so`: the sliding layers' prefill attention (their KV is BF16) on FP8 MMAs as an FP8 KV's: each chunk's keys and values rounded to E4M3 in shared memory (as the FP8 cache stores them), Q with a scale per row; `0`: BF16 MMAs. A sliding layer's tile splits its keys in two either way (2 x 32 x 16 CTAs filled 3.01 waves of 170 SMs). A sliding layer's attention for a 2,048-row chunk 633 -> 405 us, a 10K prompt +3%; KL to SGLang 0.0424 -> 0.0445 |
| `GLIMMER_PREFILL_CTX_SKIP=1` | `libglimmer.so` with the drafter: a prompt's rows before the drafter's window (2,048) of its end and of every planned checkpoint are left out of the drafter's context (its BF16 GEMMs over 5 x 6,656 features: ~8 ms a 2,048-row chunk); `0`: every row. The same tokens and steps |
| `GLIMMER_DRAFT_EMBED_NORM=0` | `libglimmer.so` with the drafter, for testing: `1` feeds the drafter's block the target's normed embedding rows instead of the raw ones. Raw: 3.5–7.7 tokens per step greedy on 5 prompts; normed 3.1–6.1 |
| `GLIMMER_DRAFT_HEAD_SCALE=0.0625` | `libglimmer.so` with the drafter, for testing: the scale of the drafter's last hidden rows when they are quantized to NVFP4 for the candidate head (the target's `lm_head`) |
| `GLIMMER_DRAFT_VOCAB=/path/ids.txt` | `libglimmer.so` with the drafter: a draft vocabulary (token ids one per line, a multiple of 128), as `Q27_DRAFT_VOCAB` for Qwen3.8-27B (which Glimmer ignores: its ids are Qwen's). Unset: the whole vocabulary but its last 64 reserved special tokens |
| `GLIMMER_LANE_ROWS=4` | `libglimmer.so` with the drafter: the verify rows of a drafted request in a batched step (16 in all at least, at most 16 a request; `0`: one row, no drafts). Measured in-process (RTX 5090 at 400 W, 192 tokens per request, greedy / temperature 1.0, tokens/s in all): 2 requests: 8 rows each 350 / 285, 12 rows 290 / 239, 16 rows 268 / 219; 4 requests: 0 rows 254 / 254, 4 rows 536 / 486, 6 rows 515 / 460, 8 rows 518 / 441, 16 rows 390 / 330; 8 requests: 0 rows 481 / 480, 3 rows 640 / 584, 4 rows 679 / 615, 6 rows 646 / 564, 8 rows 597 / 507 |
| `GLIMMER_SPEC_EXTEND=16` | `libglimmer.so` with the drafter: lookup extension for a single decoding sequence's drafted steps (`0`: off), as `QWEN4_SPEC_EXTEND`: up to `N` verify rows after the 15 drafts (32 rows in all) holding the continuation of the latest earlier occurrence of the tokens that end at the step's first token, with the same start (a match of 8 tokens after a step that accepted all its rows), back-off and window (8 rows first, doubled while all are accepted). Rows past 16 run on the decode kernels and the drafter's context takes them 16 at a time, so the tokens are the same as without it (greedy and sampled). Grammar-masked requests and batched steps do not use it. Measured (RTX 5090 at 400 W, in-process, FP8 KV): a file rewrite (`bench_spec.py` edit prompt) x1.37 / x1.38 tokens/s greedy / temperature 1.0 (15.6 -> 24.8 tokens per step; a 32-row step about 21 ms against 18.4 for 16 rows); 5 other prompts and JSON within -1..+2.5% |
| `GLIMMER_SPEC_TREE=16` | `libglimmer.so` with the drafter: a single decoding sequence's drafted steps verify a best-first tree of `N` nodes (2..32; `0`: the 16-row chain) instead of the chain: nodes are added by path probability under the drafter's distributions (scores x0.6), each row attends to its own path's keys and is drawn with its depth's key, so the tokens are the same as plain decoding (greedy and sampled). Steps that use the lookup extension or a grammar mask, and batched steps, verify chains. Measured (RTX 5090 at 400 W, in-process, FP8 KV, 9 prompts x greedy / temperature 1.0, 512 tokens): x1.21 tokens/s against the chain (a step 16.2 ms against 15.9); 20 / 24 / 32 nodes x0.96 / x0.96 / x0.93 against 16 (more tokens a step, but a step past 16 rows 1.4-2.7 ms longer) |
| `GLIMMER_SPEC_GRAPH=1` | `libglimmer.so` with the drafter: a single sequence's drafted step (draft, verify, sampling) runs as a CUDA graph, captured the second time a step of the same shape and sampling parameters runs (64 graphs at most); `0`: launched kernel by kernel. A tree step 17.7 -> 16.5 ms (+7.4% tokens/s) |
| `QWEN4_DF_TRIM=1` | `libqwen4.so`: batched DFlash 2 drafts run only the rows of each block they verify (the anchor and the drafts kept; the drafter is causal, so the drafts are the same as a whole block's). `0`: whole blocks |
| `QWEN4_BATCH_MTP` | Qwen4 with `QWEN4_SPEC=mtp:3` or another MTP depth. By default, two or more requests draft together, one MTP pass per depth. The engine drafts separately when a sequence needs to process extra prompt rows, lacks retained rows or is near its context limit. Set to `0` before startup to draft separately while keeping batched verification. |
| `NEMOCHONK_VRAM_MARGIN_GIB=0.6` | `libnemochonk.so`: VRAM left free when the routed experts are placed (the captured CUDA graphs and the display driver use it) |
| `NEMOCHONK_EXPERTS_VRAM_GIB` | `libnemochonk.so`: at most this much VRAM for the routed experts, the others in pinned host memory (default: all that is free but the margin) |
| `NEMOCHONK_ADAPT=1` | `libnemochonk.so`: an expert in host memory that a decode step picks trades places with the least used one in VRAM, a prompt chunk moves the few used clearly more (where an expert is does not change the output); `0` keeps the placement of the load |
| `NEMOCHONK_CPU_EXPERTS=1` | `libnemochonk.so` with MXFP4 experts on a CPU with AVX2: the CPU computes the experts of a decode step that are in host memory while the GPU computes the others (the same bits either way), and the experts used most move into VRAM in the background; `0`: the GPU exchanges or reads them over PCIe |
| `NEMOCHONK_CPU_THREADS` | `libnemochonk.so`: threads that compute experts (default: two less than the CPU has, at most 12) |
| `NEMOCHONK_JOIN=1` | `libnemochonk.so`: a decode step's work that can run at the same time goes in one launch; `0` launches its kernels one after the other (slower; the results differ in rounding, and the experts in host memory stay there) |
| `NEMOCHONK_DRAFTS=3` | `libnemochonk.so`: tokens the MTP block drafts per step, 0 to 3 (`SPEC=none` sets 0) |
| `NEMOCHONK_LOOKUP=1` | `libnemochonk.so` with the MTP block: a single decoding sequence's steps also verify tokens guessed from the sequence itself, up to 31 a step: the next rows of a table, list or JSON array whose text repeats but for numbers that advance by a constant step (these steps skip the MTP block's drafts), or the continuation of the latest earlier occurrence of the last 8 tokens or more. The output does not change; `0`: only the MTP block's drafts |
| `NEMOCHONK_SIFT=1` | `libnemochonk.so` with an MXFP8 output matrix: a 2-bit copy of it (220 MiB of VRAM) finds the rows that a request can pick, and only their logits are computed, with the same bits: greedy, `min_p` >= 0.001, or no `top_k`, `top_p` and `min_p` (the default; such a request draws from the whole vocabulary). The other requests (penalties, biases, grammars, logprobs, `top_k` or `top_p` without `min_p`) compute all. `0`: always all, no copy |
| `NEMOCHONK_GRAPH=1` | `libnemochonk.so`: decode steps as captured CUDA graphs; `0` launches their kernels one by one |
| `QWEN4_GRAPH_STATS` | Set to 1 to log cumulative lane graph calls, first-use misses, captures, replays and capacity evictions on engine shutdown. Leave unset to disable. |
| `QWEN4_BATCH_ROWS` | Qwen4 verification budget at startup. Choose `auto` for adaptive batched MTP or an integer from 64 (default) through 128 for a fixed budget. With 32 workers and `QWEN4_SPEC=mtp:3`, auto chooses one, two or three drafts per worker (64, 96 or 128 rows including anchors). It estimates tokens per millisecond from recent acceptance and step times separately for each active worker count. Auto honors lower draft and prefill chunk limits and reserves space for up to four rows per worker, about 0.20 GiB extra at 32 workers. DFlash 2 and `QWEN4_BATCH_MTP=0` keep the default budget in auto mode. See [measurements](benchmarks.md#adaptive-mtp). |
| `QWEN4_DF_RING=fp16` | `libqwen4.so`: the number format of DFlash 2's sliding-window KV (one ring per request) and with it the key splits of its attention in a batched step (16; one request, or up to 3 at once: 64, faster there). `fp32`: the earlier FP32 rings with 64 splits, 20.6 instead of 10.3 MiB per request and 132 instead of 33 MiB of partial sums at 32 requests. Only the drafts can differ, never the output |
| `QWEN4_MOE_VEC_MAX` | `libqwen4.so`, for testing: rows of a batched verify (several requests' DFlash 2 / MTP steps) up to which the routed experts run as decode steps do (default: every row the step can hold). Past it they run as the prefill's grouped GEMM, whose results depend on the row count, so a request's batched tokens may then differ from its tokens alone |
| `QWEN4_MTP_VOCAB=/path/ids.txt` | `libqwen4.so` with a drafter (`Engine(..., draft=...)`, comma-separated: unsloth's `mtp-*.gguf` or its directory, the directory of RadixArk's `Qwen4-35B-A3B-Dflash2`): the draft vocabulary of the MTP drafts and of the DFlash 2 candidates, token ids one per line (`tools/draft_vocab.py`); the drafts score only these rows of the lm_head (a draft outside it just gets rejected). `engine/python` sets `bench/draft-vocab/vocab-64k.txt` when unset; `none` for the full vocabulary |
| `Q27_SKINNY_CHECK=1` | Compare the skinny GEMMs with the prefill GEMMs and log the difference |
| `QJET_GG_VEC_MAX` | GGUF weights: rows (tokens) up to which the skinny GEMM takes the dp4a kernel (one lane per weight row; default 2, 0 = always the mma kernel). Both give the same outputs bit for bit; the dp4a kernel is faster for 1 to 2 rows (decode without a draft: 76 -> 82 tok/s) |
| `QJET_SKINNY_EXACT=1` | Split K for every row count as decode did before v0.6.2 (2 waves rounded up; a row's result stays independent of M) |
| `QJET_SKINNY_M1_UP=1` | The pre-v0.6.2 default: one-row calls (plain decode) split K into 2 waves rounded up, wider calls rounded down. Plain decode about 1% faster, but a token's result then depends on M, and greedy speculative decoding no longer reproduces `SPEC=none` exactly |
| `QJET_SKINNY_EXT_REDUCE_M` | Rows from which the skinny GEMM's split-K reduction runs as a separate kernel (default 1: M >= 2; at M = 1 the last CTA reduces; same result; P7-4) |
| `Q27_DRAFT_ATTN_TC=0` | The draft's attention on CUDA cores (default: tensor cores; P7-4) |
| `Q27_SKIP=norm,silu,gdn,attn,gemm,gemm4,gemm8,draft,dctx` | Skip a kind of kernel to measure its share of the time (`gemm4` / `gemm8`: FP4 / FP8 GEMMs only; `draft` / `dctx`: the draft model / its context update in a speculative step; the output is garbage) |
| `Q27_DECODE_MEMCPY=1` | Decode inputs and outputs by copies instead of mapped pinned memory |
| `QJET_ATTN_TC=0` | Decode / verify attention on CUDA cores (tree verification always uses them) |
| `QJET_ATTN_TC_DEC=0` | Decode (T = 1) attention with one warp per token (same result) |
| `QJET_ATTN_TC8_GRP=0` | With the FP8 MMAs (`QJET_ATTN_TC_F8`), compute T <= 2 in one warp instead of four (same result; static) |
| `Q27_KV_BLOCK=N` | Pages per block of the KV pool (P7-13; default the smallest count whose slice is >= 2 MiB: 57 for NVFP4, 32 for FP8, 16 for BF16). 1 lays pages out one by one (long-context decode 1.5% slower). Read at startup |
| `Q27_PAGES_HIGH=1` | Hand out KV pages from the top (tests, P7-13): the KV cache then occupies the parking areas, so every park moves pages. Read at startup |
| `QJET_KV_VMM=0` | Allocate the KV pool in one `cudaMalloc` instead of through CUDA's virtual memory management: then no KV pool memory is lent to video decoding, and NVDEC's surfaces are taken beyond the VRAM budget; Qwen4-35B-A3B's `QWEN4_EXPERTS_LEND` is off. Read at startup |
| `QJET_NVDEC_WAKE=0` / `1` | Before a video decode, wake the idle GPU by creating and destroying a CUDA context (about 0.1 s and, for that long, 0.5 GiB of device memory; no clock or power setting is changed; at most once in 2 s). Default: on under WSL2 only, where an NVDEC decode starting on a GPU idled down to P8 could hang until Windows reset it, which ends the engine process. 0: never. 1: also elsewhere. Read at the first decode |
| `QJET_ATTN_PREFILL_TC=0` | Prefill attention on CUDA cores (static) |
| `QJET_GDN_CHUNK=0` / `1` | GDN in prefill: 0 = sequential (static); 1 = the chunk prep writes W and U (P5-2, read per call). Default 2: the prep writes only (I + L)^-1 and the chunk kernel forms delta itself (P5-14, prefill +1.9% at 19K) |
| `QJET_AB_TC=1` | Prefill in_proj_a / b (T > 8): one block per 32 tokens over all of K (before P5-16, read per call). Default: K split in 4 over a cluster, partial sums added in order (prompts of 128 / 512 tokens +7.4 / +6.4%) |
| `QJET_AB_NORM=0` | Prefill: the input RMSNorm writes its fp32 rows for in_proj_a / b (before P5-17, read per call). Default: it writes only 1 / rms per token and in_proj_a / b normalizes the residual itself (bit-identical; 19K +0.5%) |
| `Q27_LM_HEAD_A4X2=0` | The NVFP4 `lm_head` with one-term NVFP4 activations (W4A4), as the published reference recordings of NVIDIA's checkpoint. Default 1: two terms (W4A4x2, `skinny_a4x2.cu`: the quantization of the activations plus that of what it left): same weights and memory, the same speed within measurement noise, as good as BF16 activations on that head (PQ-21). No effect on a checkpoint with an FP8 `lm_head` |
| `Q27_MLP_FUSED=0` | Prefill MLP: gate \| up as a BF16-output GEMM, then SiLU and NVFP4 quantization in a separate kernel. Default 1: one GEMM (`gemm_mma.cu`) whose epilogue writes silu(gate) * up as the down GEMM's NVFP4 activations (prefill +2% at 19K / 73K, P5-12) |
| `Q27_MLP_BF16=0` | With `Q27_MLP_FUSED=0`: fp32 outputs for the prefill MLP's gate \| up |
| `Q27_SPEC_PATHS=K` | Paths of tree verification (default 1 = a chain; 2 / 4 accept more but take longer and break even; `Q27_SPEC_TREE` builds better trees) |
| `Q27_LOOKUP=1` | Lookup drafting (off: no gain with the 8-row chain) |
| `Q27_SPEC_PIPELINE=0` | Enqueue a speculative step after reading the previous result (default 1: before) |
| `QJET_SKINNY_WAVES` / `QJET_SKINNY_FIT` / `QJET_SKINNY_L2_CHUNKS` / `QJET_ATTN_WAVES` / `QJET_ATTN_MIN_KEYS` / `QJET_ATTN_PREFETCH` / `QJET_ATTN_TC_SPLITS` | Tuning |
| `QJET_LIB` / `Q27_TRACE` | Another build of the engine library: a file (`libq27.so`, used for every model) or a build directory, where the library of the checkpoint's architecture is picked by its `config.json` `model_type`, or a GGUF file's `general.architecture` (`qwen3_5` / `qwen35`: `libq27.so`; `qwen4_moe` / `qwen4exp`: `libqwen4.so`, work in progress; the default directory is `/build/engine`, on Windows `engine/build`) / where a `-DQ27_TRACE` build writes its timeline |
