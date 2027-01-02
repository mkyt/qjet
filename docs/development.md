# Development

How the engine is checked, the tests, and where things are. [architecture.md](architecture.md) explains the design and
[decisions.md](decisions.md) lists the measured reasons behind each choice, including the options that were tried and
dropped. Task IDs in code comments (such as `P7-8`) refer to entries there.

## Correctness and quality

The engine is checked against a PyTorch reference implementation of the model (`reference/`): the next-token
distributions over 35,328 positions of Japanese and English prose and code (the "golden" set, `bench/golden/`) agree
with the reference at least as closely as the reference agrees with itself under a different KV cache type (KL 0.036).
Against the BF16 original the default configuration is at KL 0.043 (0.0071 with unsloth's `UD-Q4_K_XL` GGUF);
GSM8K, BFCL v3, long-context needle retrieval and a Japanese set are in [docs/benchmarks.md](benchmarks.md).
Qwen4-35B-A3B is checked against llama.cpp on the same GGUF (next-token distributions of the prefill and of decoding)
and against a reference of each part written from the model's definition ([Quality](models/qwen4-35b-a3b.md#quality)).
Muse Glimmer 1.5 30B is checked against SGLang's Muse Glimmer branch on the same checkpoint and against a PyTorch
reference of the model and of its vision tower (`reference/glimmer/`; [Quality](models/muse-glimmer-1.5-30b.md#quality)).

```bash
scripts/download-weights.sh --dev           # also NVIDIA's checkpoint, used by the reference model and the tests
scripts/download-golden.sh                  # the reference recordings (GitHub Releases)
docker compose --profile dev run --rm dev bash -c 'cd reference && Q27_LM_HEAD_A4X2=0 python -m golden engine --prompts ../bench/golden/prompts.jsonl --out ../cache/engine.jsonl.gz'
docker compose --profile dev run --rm dev-cpu bash -c 'cd reference && python -m golden compare ../cache/engine.jsonl.gz ../bench/golden/ref-gpu.jsonl.gz'
```

`golden engine` loads the weights on the GPU (about 20 GB): stop the `serve` service first. It runs with
`Q27_LM_HEAD_A4X2=0` here because the published recordings of NVIDIA's checkpoint have one-term lm_head activations
(expect a KL of about 0.037); the engine's default is two terms, to be compared with a reference recorded the same
way (`python -m golden ref --device cuda --prompts ../bench/golden/prompts.jsonl --out ...`, KL about 0.028).

The recordings are about 8 MB each: the reference model with a BF16 KV cache (`ref-gpu`, what the engine is compared
with), with an FP8 KV cache (`ref-gpu-kvfp8`, the noise floor), the BF16 original (`ref-gpu-bf16model`) and images
(`vision-ref`, one term as well). `reference/golden.py ref --lm-head-terms 1` records the first three again from the checkpoints in minutes (`ref-gpu-bf16model` needs the 55.6 GB BF16 original).

## Tests

The `dev` image (dev/Dockerfile: the CUDA toolkit, PyTorch) builds the engine and runs the tests; `dev-cpu` is the same image without the GPU. Every kernel is the engine's own, the prefill GEMMs included (`engine/src/common/gemm_mma.cu`, on
`mma.sync` and TMA; they replaced CUTLASS's SM120 kernels with bit-identical results), so the engine has no
dependency beyond the CUDA toolkit. Unit tests:

```bash
docker compose --profile dev run --rm dev-cpu python -m pytest -q frontend/tests                # server: parsing, admission (seconds)
docker compose --profile dev run --rm dev-cpu python -m pytest -q engine/tests_cpu              # weight file readers, prefix cache, C ABI; no GPU (CI runs them too)
docker compose --profile dev run --rm dev-cpu bash -c 'cd reference && pytest -q'               # reference model on the CPU (seconds; -m slow: every layer, about 11 min and 10 GB of RAM)
docker compose --profile dev run --rm dev bash -c 'cmake -S engine -B /build/engine -G Ninja && cmake --build /build/engine && cd engine/tests && python -m pytest -q'   # kernels against PyTorch (GPU, about 3 min)
```

`cmake -DQJET_LINEINFO=ON` adds the source lines to the device code, for a profiler or `cuobjdump`; the machine code is the
same, and a library takes several times the space.

End-to-end checks against a running server (`docker compose up -d serve`; `--build` to test a change), from the host (standard library only):

```bash
python3 scripts/smoke_test.py                # a few requests
python3 scripts/api_test.py                  # OpenAI / Anthropic APIs: streaming, tool calls, reasoning
python3 scripts/vision_api_test.py           # images and videos
python3 scripts/concurrency_api_test.py      # conversations and images at once
```

They name the model the server has loaded. Where a request's text alone is compared with its text among others,
Qwen3.8-27B needs a server with `Q27_DETERMINISTIC=1`; without it those checks say `SKIP` when the texts differ.

The integration tests under `scripts/` (`decode_consistency.py`, `multiseq_test.py`, `prefix_cache_test.py`, `cache_disk_test.py`,
`kv_offload_test.py`, `needle_test.py`, `spec_sampling_test.py`, ...) each describe their use in the docstring at the top.

### Adding a setting

A setting is an entry of `config.SCHEMA` (`frontend/config.py`) and a line of `UI` in `frontend/catalog.py` (its label,
group and level). The configurator is drawn from these: **All settings** has a control for every entry, whatever its
level, and the level says whether the setting is also among the server's or the model's. `HELP` in the same file is for a line
under the control where the label does not say what changes. Then regenerate the tables of
[configuration.md](configuration.md) with `python3 frontend/config.py schema`.

Three tests keep the configurator complete (the `settings` workflow runs them, for pull requests too):

- a setting of the schema without a line in `UI` fails (`test_catalog.py`),
- a variable of `compose.yaml` or of configuration.md's "Other variables" that is no setting fails, unless `ENV_ONLY` in
  `frontend/catalog.py` names it with the reason (`test_catalog.py`),
- every setting is changed through its control on the page, saved, and compared with what the files then say
  (`test_configurator_settings.py`; it needs Node.js, which the `dev` image does not have: run it on the host with
  `uv run --with pytest python -m pytest -q frontend/tests/test_configurator_settings.py`).

## Repository layout

```
engine/       the engine: src/common/ the shared kernels (GEMMs, attention, GDN, GGUF blocks, sampling, video) and
              runtime (memory, loaders, C API); src/models/ each model's forward pass, loader, drafts and vision
              tower, built as libq27.so, libqwen4.so, libglimmer.so and libnemochonk.so, which load
              libqjet_common.so
frontend/     the HTTP server (OpenAI / Anthropic APIs, chat template, tool-call parsing, scheduler); models/: what differs
              by model (settings, chat format and its grammars, images), with each model's checkpoints
qjet/         shared by the server, the downloads and the scripts: names of weights, headers of model files (no PyTorch;
              qjet/__init__.py lists the modules)
reference/    PyTorch reference models (qwen27b/, qwen4/, glimmer/, nemochonk/), the checkpoint formats (formats/) and
              the delta rule (gdn.py) they share, golden recordings
scripts/      weight download, end-to-end tests, benchmarks, quality evaluations, building gdnfp4;
              windows/: the Windows package (package.ps1, start.cmd) and serve.cmd for WSL2
windows/tray/ the tray app of the Windows package (Win32, C++)
tools/        memory plan / roofline calculator, draft vocabulary builder
micro/        microbenchmarks of the GPU (bandwidth, MMA peaks, PCIe)
Dockerfile    the serving image (the engine libraries, the server and three Python packages; 280 MB, ghcr.io/mkyt/qjet)
dev/          the development image (CUDA, PyTorch for the reference and the tests)
bench/        golden prompts, draft vocabulary, test images
docs/         architecture, decisions, configuration, benchmarks
```
