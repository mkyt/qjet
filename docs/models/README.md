# Models

QJet runs four models, each with an engine library of its own over the same kernels, behind the same server and API.
This page compares them, says which weight files each one takes and how to download them; each model's page has its
specification, weights, settings, benchmarks and quality:

- [Qwen3.8-27B](qwen3.8-27b.md)
- [Qwen4-35B-A3B](qwen4-35b-a3b.md)
- [Muse Glimmer 1.5 30B](muse-glimmer-1.5-30b.md)
- [NemoChonk Nano 95B A7B](nemochonk-nano-95b-a7b.md)

## Weight formats

**safetensors** here means a quantized checkpoint as its publisher made it (NVFP4 or MXFP4); **GGUF** means the files
llama.cpp runs. Qwen4-35B-A3B also loads [Basalt packs](qwen4-35b-a3b.md#basalt-packs) with NVFP4 experts. All load as they are: nothing is converted on disk.

| Model | safetensors | GGUF |
| --- | --- | --- |
| [Qwen3.8-27B](qwen3.8-27b.md#weights) | **Yes**: NVFP4 (`gdnfp4`, `nvidia`, `quasar`, and other NVFP4 checkpoints and fine-tunes, `ORG/NAME`) | **Yes**: llama.cpp's quantizations from IQ1 to Q8_0, NVFP4 and F8_E4M3, fine-tunes too |
| [Qwen4-35B-A3B](qwen4-35b-a3b.md#weights) | **Yes**: NVFP4 experts (`qwen4-nvfp4`, RadixArk's release) | **Yes**: unsloth's quantizations from `UD-IQ1_S` to `Q8_0`, except `UD-Q8_K_XL`; others' in the same types; the n-gram table from [another file](qwen4-35b-a3b.md#another-n-gram-table) if you like |
| [Muse Glimmer 1.5 30B](muse-glimmer-1.5-30b.md#weights) | **Yes**: NVFP4 (`glimmer`, meta-models' checkpoint) | **Yes**: llama.cpp's quantizations, for example unsloth's `UD-Q4_K_XL` |
| [NemoChonk Nano 95B A7B](nemochonk-nano-95b-a7b.md#weights) | **Yes**: MXFP4 (`nemochonk`, Mistral's release) | **Yes**: for example `IQ3_XXS`, for a PC with less host RAM |

No model runs from an unquantized (BF16) checkpoint, and of the Qwen models and Muse Glimmer a GGUF with BF16 or F16
matrices is refused (unsloth's `UD-Q8_K_XL`). The download
script reads a checkpoint's headers first and refuses weights the engine cannot run before it downloads them.

## Features

| | Qwen3.8-27B | Qwen4-35B-A3B | Muse Glimmer 1.5 30B | NemoChonk Nano 95B A7B |
| --- | --- | --- | --- | --- |
| Kind | dense | mixture of experts, 3B active | dense | mixture of experts, 7B active |
| Context (default / longest) | 262,144 | 262,144 / 1,048,576 (KV cache partly in host RAM) | 1,048,576 | 131,072 / 1,048,576 |
| Requests at once (default / most) | 8 / 16 | 4 / 32 | 8 / 16 | 8 / 8 |
| Images / videos | yes / yes | yes / yes | yes / yes | yes / no |
| Speculative decoding (`SPEC`) | DSpine, or DFlash2 | DFlash 2, or MTP | DFlash 2 | MTP |
| KV cache types (default first) | `nvfp4`, `fp8k_nvfp4v`, `fp8`, `bf16` | `fp8`, `nvfp4`, `fp8k_nvfp4v`, `fp16` | `int8`, `fp8`, `fp8k_nvfp4v`, `nvfp4`, `bf16` | `fp8`, `fp8k_nvfp4v`, `nvfp4` |
| [Reasoning effort](../api.md#reasoning-effort) (default first) | `xhigh`, `medium`, `low`, none | `high`, `xhigh`, `low`, none | `xhigh`, `high`, `medium`, `low`, none | `high`, `max`, `low` |
| [LoRA adapters](#lora-adapters) | yes | yes, but not on the routed experts | yes | no |
| Host RAM of the PC, at least | 16 GB | 16 GB (32 GB for 1M tokens) | 16 GB | about 28 GB free for the release, 13 GB for the GGUF `IQ3_XXS` |
| Shipped profiles | `qwen3.8-27b-nvfp4`, `qwen3.8-27b-gguf` | `qwen4-35b-nvfp4`, `qwen4-35b-gguf`, `qwen4-35b-gguf-1m` | `muse-glimmer-30b-nvfp4`, `muse-glimmer-30b-gguf` | `nemochonk-nano-mxfp4`, `nemochonk-nano-gguf` |

Tool calls, structured output, a prefix cache and the OpenAI and Anthropic APIs work with all of them
([api.md](../api.md)). Speeds side by side: [benchmarks.md](../benchmarks.md#all-models).

## LoRA adapters

`model.lora` (`QJET_LORA`) applies LoRA adapters to the weights, whether they are NVFP4 or a GGUF:

```bash
# in .env, or as lora = "..." under [model] of a profile
QJET_LORA=ORG/NAME                        # an adapter's repository
QJET_LORA=ORG/NAME:checkpoint-500*0.5     # one of several in it (a folder or a file), at half strength
QJET_LORA=ORG/ONE,ORG/TWO*0.8             # two at once: their changes add up
scripts/download-weights.sh && docker compose up -d serve
```

- **Formats.** PEFT adapters (`adapter_config.json` with `adapter_model.safetensors`; rsLoRA, `rank_pattern` and
  `alpha_pattern` included) and llama.cpp's GGUF adapters (F32, F16, BF16, Q8_0). A path to a PEFT folder or a `.gguf`
  file works too; with Docker, one the container sees (`./hf` is `/hf` there).
- **What they may change.** The attention, GDN and MLP projections and the `lm_head`; of Qwen4-35B-A3B the shared
  expert's, not the routed experts'. An adapter that changes anything else (embeddings, whole modules, biases, DoRA),
  or is of another model, stops the start with a message that names it.
- **How.** The weights stay as they are; each projection adds the adapter's own product to its output, in decode,
  speculative steps, prefill and batches. The adapters are chosen when the engine starts and apply to every request.
- **Cost.** VRAM from the KV pool (about 0.3 GiB for rank 16 on every projection of Qwen3.8-27B), and time for each
  adapted projection. Measured with one published adapter per model (RTX 5090 at 400 W, WSL2, in-process, a prompt of
  16,384 tokens, without → with the adapter):

  | Model, adapter | Prefill (tok/s) | Decode step (ms) | Speculative step (ms) |
  | --- | ---: | ---: | ---: |
  | Qwen3.8-27B `gdnfp4`, rank 16 on every projection | 12,850 → 8,160 | 10.7 → 13.2 | 14.1 → 17.5 |
  | Qwen4-35B-A3B `UD-Q4_K_XL`, rank 32 on attention, GDN and the shared expert | 15,940 → 14,140 | 3.8 → 4.7 | 3.7 → 4.9 |
  | Muse Glimmer 1.5 30B NVFP4, rank 32 on the attention of 13 layers | 13,090 → 12,740 | 12.3 → 12.5 | 14.5 → 16.7 |

- **The model's habits change with the adapter.** One trained without reasoning may answer without it. With thinking on,
  `tool_choice` `required` or a named function then does not take effect: the server forces the call after the
  reasoning's end. Turn thinking off for such requests.
- **Speculative decoding** keeps working: the drafter does not know the adapter, so a strong one lowers the acceptance,
  not the correctness.

## Strengths and limits

- **Qwen3.8-27B in NVFP4** (`gdnfp4`, the default) is the fastest way to run the 27B model:
  [juzbox/Qwen3.8-27B-NVFP4-GDN](https://huggingface.co/juzbox/Qwen3.8-27B-NVFP4-GDN), NVIDIA's NVFP4 checkpoint with
  its Gated DeltaNet projections quantized to NVFP4 as well. Quantization costs a little: golden KL 0.043 to the BF16
  original.
- **Qwen3.8-27B from a GGUF** is the closest to the BF16 original (golden KL 0.0071 for unsloth's `UD-Q4_K_XL`, the
  same as llama.cpp on the same file), at about 0.85 times the decode and 0.35–0.5 times the prefill of `gdnfp4`. Fine-tunes
  published as GGUF load the same way, and smaller files leave more room for the KV cache.
- **Qwen4-35B-A3B** is a mixture of experts with 3B active parameters: the fastest decode of the four, 3.1x `gdnfp4`'s prefill at
  152K tokens and 1.2–1.7x its decode on code and prose (level on JSON).
  Its 11.5 GB n-gram embedding table is read from the SSD as tokens need it (`QWEN4_PLE_IO=ram` pins it in host RAM
  instead, with 32 GB of RAM: decode 2–3% faster on Windows, 5–9% under WSL2); it is a little weaker
  than Qwen3.8-27B at parallel tool calls and Japanese ([Quality](qwen4-35b-a3b.md#quality)).
- **Muse Glimmer 1.5 30B** keeps the KV cache of only 13 of its 52 layers for the
  whole context, so 1,048,576 tokens fit in VRAM; it is the best of the four at tool calls (BFCL 93.6%) and decodes
  one request more slowly than Qwen3.8-27B, but reads long prompts faster (figures for meta-models' NVFP4 checkpoint;
  from a GGUF it reads long prompts 0.4 times as fast).
- **NemoChonk Nano 95B A7B** (Mistral's release) is larger than the card: its experts are split between VRAM and host
  RAM, and the CPU computes the ones in RAM. It needs about 28 GB of free host RAM, and long prompts are slow.

## Downloads

The [configurator](../configuration.md#configurator) (`scripts/configurator.sh`; Windows: **Models** or **Settings** in the
tray menu) downloads a model with its draft and makes it the one the server runs. These are the checkpoints of the shipped
[profiles](../configuration.md#settings-files-and-profiles); it lists more, and searches Hugging Face for others:

| Model | `model.weights` (`WEIGHTS`) | Downloads (into `./hf`) | Size |
| --- | --- | --- | ---: |
| Qwen3.8-27B, NVFP4 | `gdnfp4` | the gdnfp4 checkpoint (19.5 GB) and the DSpine draft (4.1 GB) | 23 GB |
| Qwen3.8-27B, GGUF | `unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_XL` | the one GGUF file (17.7 GB), `mmproj-BF16.gguf` (the vision tower, 0.9 GB) and the DSpine draft | 22.7 GB |
| Qwen4-35B-A3B, GGUF | `unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL` | the two GGUF files (24.7 GB and the 11.5 GB n-gram table), `mmproj-BF16.gguf` and RadixArk's DFlash 2 drafter (0.8 GB) | 37.9 GB |
| Qwen4-35B-A3B, NVFP4 | `qwen4-nvfp4` | RadixArk's release without its BF16 n-gram table (26.4 GB; its MTP layer and vision tower are in it), the GGUF's 11.5 GB table and the DFlash 2 drafter | 38.7 GB |
| Muse Glimmer 1.5 30B, NVFP4 | `glimmer` | meta-models' NVFP4 checkpoint (17.4 GB) and its DFlash 2 drafter (1.9 GB) | 19.3 GB |
| Muse Glimmer 1.5 30B, GGUF | `unsloth/Muse-Glimmer-1.5-30B-GGUF:UD-Q4_K_XL` | the GGUF file (15.7 GB), its mmproj GGUF (the vision tower, 3.9 GB) and the DFlash 2 drafter | 21.4 GB |
| NemoChonk Nano 95B A7B, MXFP4 | `nemochonk` | Mistral's release (63.3 GB, its vision tower is in it) and a DFlash 2 drafter (1.1 GB) | 64 GB |
| NemoChonk Nano 95B A7B, GGUF | `ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF:IQ3_XXS` | the GGUF (37 GB, for a PC with less host RAM), its mmproj GGUF and the DFlash 2 drafter | 41.5 GB |

### From the command line

Without the configurator, for example on a machine without a browser: choose a profile, download what it needs, start.

```bash
python3 frontend/config.py list                          # the profiles
python3 frontend/config.py set profile qwen4-35b-gguf    # kept in config/qjet.toml for later starts
scripts/download-weights.sh                              # its weights and drafter into ./hf
scripts/serve.sh up
```

`--profile NAME` on `scripts/download-weights.sh` and `scripts/serve.sh up` takes another profile for that command only.
For other weights, put `WEIGHTS=ORG/NAME:QUANT` in `.env` next to `compose.yaml` (it wins over the profile's), then
`scripts/download-weights.sh` and `docker compose up -d serve`, which recreates the container with it.

Without `--profile` or `--weights`, `scripts/download-weights.sh` downloads what the server would start with: the
profile of `config/qjet.toml` (or `QJET_PROFILE`), with `WEIGHTS` and `SPEC` of the environment or `.env` over it.

### Good to know

- **Resuming and checking.** An interrupted download resumes when the command is run again; every file is checked
  against its SHA-256 before it takes its final name, and files already there are not downloaded again. Before it
  downloads anything, the script reads the checkpoint's headers (a few MB) and refuses weights the engine cannot run,
  so a wrong name fails in seconds rather than after 20 GB. `--dry-run` lists the files without downloading them.
- **Where the weights go.** `./hf` is a Hugging Face cache (`hub/models--<org>--<name>/`), so it can be shared with
  other tools; make it a symlink first to keep the weights on another disk. Several models can be there at once: choose
  one in the configurator. The stats page switches too, until the server restarts: among the downloaded weights of the
  model in use, and to another model with its profile (an engine restart).
- **Other GGUF files.** A GGUF is named as llama.cpp's `-hf` names it: `ORG/NAME:QUANT`, `ORG/NAME@REVISION:QUANT`, or
  a path to a `.gguf` file. Every unsloth quantization of Qwen3.8-27B runs except `UD-Q8_K_XL`, and fine-tunes of it
  as GGUF too; of Muse Glimmer 1.5 30B, every one that fits except `BF16` (`Q8_0`, 29.6 GB, leaves no room
  for the KV cache); of Qwen4-35B-A3B, every one from `UD-IQ1_S` to `Q8_0` except `UD-Q8_K_XL` (BF16 experts), those past
  `UD-Q4_K_XL` with host RAM for the full context (only `UD-Q4_K_XL` is measured)
  ([GGUF files](qwen3.8-27b.md#gguf-files), [Muse Glimmer](muse-glimmer-1.5-30b.md#gguf-files),
  [Qwen4-35B-A3B](qwen4-35b-a3b.md)).
- **Basalt packs of Qwen4-35B-A3B** with NVFP4 experts: `ORG/NAME` where the repository has only one, else
  `ORG/NAME:NVFP4` ([details](qwen4-35b-a3b.md#basalt-packs)).
- **Another n-gram table for Qwen4-35B-A3B**: `QWEN4_PLE_TABLE=ORG/NAME:QUANT` ([details](qwen4-35b-a3b.md#another-n-gram-table)).
- **Other NVFP4 checkpoints** of Qwen3.8-27B, such as fine-tunes: [Other checkpoints](qwen3.8-27b.md#nvfp4-checkpoints-safetensors).
- <a id="another-dflash-2-drafter"></a>**Another DFlash 2 drafter.** Several people publish drafters for these models, such as
  ones trained on a language, on agents' transcripts or for a fine-tune. `model.draft_model` (`QJET_DRAFT_MODEL=ORG/NAME[@REVISION]`, or
  a folder) with `SPEC=dflash2` uses one instead of the drafter tested here; the configurator finds them (**Settings**,
  **DFlash 2 drafter from**). The engine is built for one shape of drafter per model, so the download, the configurator and the
  start first compare `config.json` and the tensors' headers, and say what differs: dimensions, block size, mask token, the
  layers whose features it reads and how, rotary positions, number formats. To ask without downloading:
  `scripts/download_weights.py --check-draft ORG/NAME --family nemochonk` (or `qwen3_5`, `qwen4_moe`, `muse_glimmer`).
  What runs is BF16, and ModelOpt's NVFP4 except for Qwen4-35B-A3B; GGUF, MLX, compressed-tensors and speculators files do not.
  A drafter changes the speed and never the text: one trained on other features than it says only has few drafts accepted,
  which the chat page shows under each answer.
- **No draft.** `SPEC=none` downloads and loads no draft model (slower decode, a little more KV cache).
- **Removing weights.** **Remove** in the configurator's Models view, or `scripts/download_weights.py --remove WEIGHTS`
  (`--dry-run` first lists what it deletes): the repository's folder, or for one quantization or Basalt pack of a
  repository that holds others, only its files. The draft model stays. `--list` prints what the folder holds.
- **Checking a checkpoint first.** `scripts/download_weights.py --check --weights ORG/NAME[:QUANT]` reads only the
  headers (a few MB) and says whether the server runs it, its size, whether its tokenizer and chat template are the
  model's, and a repository's GGUF quantizations (`--all-quants` reads each one's header) or Basalt packs; the configurator's
  **Check** shows the same.
- **A repository that changes.** Authors upload newer files under the same names. The first download takes the newest
  version (commit), and a name without `@REVISION` then stays at it: a newer upload is never downloaded by itself.
  - **In the configurator**, the checkpoint shows its version, and **Versions** opens the rest: **Check for a newer
    version** compares the files themselves (a change of the README alone is no new version) and says what the update
    downloads; **Download and use it** puts it beside the old version, which the server uses until the new one is
    complete; **Use** goes back to a version in the folder, **Delete** frees its space, and **Pin this version** writes its commit in the
    preset (`ORG/NAME@COMMIT:QUANT`), so that another PC gets the same files. LoRA adapters and n-gram tables have the same.
    The figures in these documents are of the version marked **the version measured**.
  - **From the command line**: `scripts/download_weights.py --versions weights ORG/NAME:QUANT` (or `lora`, `table`) says the
    same, `--version weights ORG/NAME:QUANT COMMIT` selects a version, and `--update` on it or on
    `scripts/download-weights.sh` moves everything the run downloads to the newest.
  - Each quantization, adapter and table has a version of its own: updating one leaves the others where they are.

  One exception: unsloth
  updated the MTP layer of the Qwen4-35B-A3B GGUF on 2026-12-07 (more draft tokens accepted), and `QWEN4_SPEC=mtp:D`
  downloads that MTP GGUF (2 GB) by itself; the model files stay (only their built-in MTP layer changed, which qjet
  does not read).

The Windows package downloads the weights of its `WEIGHTS` at the start, with the progress in the tray
([Windows (native)](../installation.md#windows-native)).
