"""The settings in detail, by key: the Meaning column of docs/configuration.md (config.py schema). Markdown, as the
page shows it; config.py's own `doc` of a setting is the short form (settings without an entry here)."""

DETAILS = {
    "server.host": (
        "Address to listen on. `0.0.0.0`: the network ([Using it from other "
        "machines](#using-it-from-other-machines)). With Docker, the address published on the host: the server in "
        "the container always listens on all its addresses"),
    "server.port": (
        "Port of the API and the web UI. With Docker, the port published on the host; in the container it stays 8000"),
    "server.api_key": (
        "API key that every request except `/health` must send, as `Authorization: Bearer KEY` (OpenAI clients, Codex, "
        "Anthropic's `ANTHROPIC_AUTH_TOKEN`) or `x-api-key: KEY` (Anthropic's `ANTHROPIC_API_KEY`). Requests from this "
        "PC need it too. The stats page and the chat page ask for it once per browser. Unset: no key "
        "([Using it from other machines](#using-it-from-other-machines))"),
    "server.trusted_origins": (
        "Web origins (`scheme://host[:port]`, comma-separated; `*`: any) whose pages may send POST requests from a "
        "browser, besides the server's own. The server sends no CORS headers, so such a page can only send them, not "
        "read the answers ([Using it from other machines](#using-it-from-other-machines))"),
    "server.engine_autostart": (
        "0: the server starts with the engine stopped (no VRAM in use). Requests get 503 until it is started at "
        "`/ui` or with `POST /admin/engine`; with `ENGINE_IDLE_UNLOAD_S` above 0, the first generation request loads "
        "it instead"),
    "server.idle_unload_s": (
        "Seconds without a request after which the engine stops and frees its VRAM; the next generation request "
        "loads it again and waits for it ([Unloading when idle](#unloading-when-idle)). 0: off, the engine stays "
        "ready"),
    "server.model_switch": (
        "1: a request whose `model` names another profile loads that model when the one in use is idle, and gets 503 "
        "with `Retry-After` while it is not; `GET /v1/models` lists the models that can be named "
        "([Switching models by request](#switching-models-by-request)). 0: `model` is ignored, the model in use answers"),
    "server.model_switch_idle_s": (
        "Seconds after the last response during which the model still counts as in use, so that a client between two "
        "requests (an agent running a tool) does not lose it. 0: a request may switch the model as soon as no other "
        "runs"),
    "server.stats_sample_s": (
        "Seconds between the GPU samples (NVML: utilization, power, clocks, temperature, memory) of the stats page "
        "`/ui`; the last 10 minutes are kept. 0: no sampling (the page still shows requests, VRAM and the log)"),
    "server.api_dump_dir": (
        "Debugging: write the body of every POST to this directory, created if missing (to see what a client sends; "
        "may contain personal data). In the Windows package, a full path in `qjet.toml` (`server.api_dump_dir`)"),
    "server.ram_reserve_gib": (
        "Host RAM kept available: the engine does not start if the pinned host memory it would add (Qwen4-35B-A3B's "
        "`QWEN4_EXPERTS_RAM_GIB`) leaves less than this available. Pinned memory is never swapped out, and a host "
        "that swaps stalls everything"),
    "server.load_threads": (
        "Threads that read the weight files ahead of the uploads (the bytes loaded are the same with any number). On "
        "WSL2 one read stream from a Windows drive (`/mnt/d`, virtiofs) gets 1.2–1.5 GB/s; 4 to 16 threads reach the "
        "filesystem's 2.6–2.8 GB/s, and the engine starts in about 10 s instead of 18–21 s. A copy of the weights on "
        "the Linux file system, `cache/weights/<org>--<name>/<revision>/` (`cp -L` of the HF snapshot; used before "
        "the HF cache when present; the serve container sees it when `compose.override.yaml` mounts "
        "`./cache/weights:/work/cache/weights:ro`), starts in about 3.3 s while it is in the page cache"),
    "model.weights": (
        "`gdnfp4`: GDN projections in NVFP4, attention projections FP8 "
        "([juzbox/Qwen3.8-27B-NVFP4-GDN](https://huggingface.co/juzbox/Qwen3.8-27B-NVFP4-GDN), pinned revision, "
        "`scripts/download-weights.sh`; PQ-14). `nvidia`: NVIDIA's checkpoint as is (GDN / attention projections "
        "FP8). A GGUF, named as llama.cpp's `-hf` names it: `ORG/NAME:QUANT` or `ORG/NAME@REVISION:QUANT` (e.g. "
        "`unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_XL`), or a `.gguf` file; everything from it, llama.cpp's blocks as they "
        "are, the tokenizer and chat template from its header and the vision tower from the repository's "
        "`mmproj-BF16.gguf` (see [GGUF files](models/qwen3.8-27b.md#gguf-files); `scripts/download_weights.py --weights ORG/NAME:QUANT` "
        "fetches both). unsloth's `UD-Q4_K_XL` (17.7 GB) is closer to the BF16 original than gdnfp4 (golden KL "
        "0.0071 against 0.043) but slower: prefill about 0.35 times, decode about 0.85 times. A Basalt pack of "
        "Qwen4-35B-A3B with NVFP4 experts: `ORG/NAME` where the repository has only one, else `ORG/NAME:PACK` with the end "
        "of the file's name (`jesdga/Qwen4-35B-A3B-Basalt:NVFP4`), or a `.basalt` file "
        "([Basalt packs](models/qwen4-35b-a3b.md#basalt-packs)). `quasar`: the "
        "QUASAR-QAT checkpoint, every projection NVFP4, weaker at parallel tool calls (`scripts/download-weights.sh "
        "--quasar`; its BF16 `lm_head` is replaced by NVIDIA's NVFP4 one through `Q27_LM_HEAD_CKPT`). Or another "
        "NVFP4 checkpoint of Qwen3.8-27B on the Hugging Face Hub, e.g. a fine-tune: `ORG/NAME` (its main branch) or "
        "`ORG/NAME@REVISION`, downloaded with `scripts/download_weights.py --weights ORG/NAME` (which first checks "
        "that the engine takes it) or `scripts/download-weights.sh --repo ORG/NAME` (see [Other "
        "checkpoints](models/qwen3.8-27b.md#nvfp4-checkpoints-safetensors)). A GGUF of Qwen4-35B-A3B, named the same way, e.g. "
        "`unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL` (both files, the n-gram table in pinned host memory: 11.5 GB of "
        "RAM), with RadixArk's DFlash 2 drafter (`libqwen4.so`; see [Qwen4-35B-A3B](models/qwen4-35b-a3b.md)). `qwen4-nvfp4`: RadixArk's "
        "release of it with NVFP4 experts ([The NVFP4 release](models/qwen4-35b-a3b.md#the-nvfp4-release)). `nemochonk`: Mistral's "
        "release of NemoChonk Nano 95B A7B, or a GGUF of it (see [NemoChonk Nano](models/nemochonk-nano-95b-a7b.md)). Or a model "
        "directory inside the container. From Python: `qjet.paths.engine_target(...)`; scripts take `--weights`"),
    "model.spec": (
        "`dspine` (speculative decoding with the DSpine draft, `tencent/Qwen3.8-27B-DSpine-b16`: blocks of up to 16, "
        "adaptive width; Qwen3.8-27B only), `dflash2` (the DFlash2 draft, blocks of 8; Qwen4-35B-A3B: the drafter "
        "`drafter` names, Muse Glimmer: its DFlash 2 drafter), `mtp` (NemoChonk: the MTP block of the checkpoint, up to 3 "
        "drafts per step, instead of its default, a DFlash 2 drafter with blocks of 16) or `none`. A `dspine` of a Qwen4-35B-A3B or Muse Glimmer "
        "profile counts as `dflash2`. Unset with only DFlash2 downloaded "
        "(a checkout from before DSpine became the default), the server uses DFlash2 and logs a warning; "
        "`scripts/download-weights.sh` gets DSpine"),
    "model.drafter": (
        "the drafter of the speculative steps (`spec_begin` / `spec_step`; `dflash:D` with D 1..7, `mtp:D`, `none` "
        "for plain steps). Default: `dflash:7` when the DFlash 2 drafter is loaded, else `mtp:5`. "
        "`Engine.spec_set_drafter` changes it at run time; the server loads only the drafter it names. D is the most "
        "drafts of a step: one request alone takes the depth that pays, step by step (`QWEN4_SPEC_ADAPT`), and batched "
        "or grammar-masked MTP steps at most 3. Measured over 14 texts (one request, 320 tokens, the updated MTP layer of "
        "2026-12-07), `mtp:5` is 8% faster than `dflash:7` at temperature 0.6 and 6% greedy (harmonic means): prose "
        "+4–21%, DFlash 2 ahead on mathematical reasoning (902 against 750 tok/s) and greedy JSON (689 / 650)"),
    "model.draft_model": (
        "the DFlash 2 drafter of `spec = dflash2`, instead of the one tested with the model, e.g. one trained for a language "
        "or a fine-tune ([Another DFlash 2 drafter](models/README.md#another-dflash-2-drafter)): `ORG/NAME[@REVISION]` of a "
        "Hugging Face repository, or a folder with `config.json` and `model.safetensors`. It needs the dimensions the "
        "engine is built for; `scripts/download_weights.py --check-draft NAME --family FAMILY` says whether it has them, "
        "and the download and the start check it too. A drafter does not change what the model writes, only the speed. "
        "With `spec` unset, naming one means `dflash2`; not used with `spec = dspine` or `mtp`, or `drafter = mtp:D`"),
    "model.vision": (
        "Image input. `host`: the vision tower's BF16 weights (0.86 GiB) stay in pinned host memory and are streamed "
        "to the GPU one layer ahead of the computation; the KV pool loses 192 tokens, small images take +13 ms (the "
        "copy is about 20 ms), 1024x1024 and larger +1–4 ms; output identical to `bf16`. `fp8`: E4M3 weights with "
        "per-row scales on the GPU, widened per layer (0.43 GiB; embedding error about 3x that of `bf16`, answers "
        "can change). `bf16`: BF16 weights on the GPU (fastest, 0.86 GiB). `off`: requests with images get HTTP 400 "
        "(the engine library's default). Activations and the weight staging (90 MiB) share the prefill's buffers. "
        "Muse Glimmer 1.5 30B: `host` keeps its tower's MXFP8 / NVFP4 matrices (1.6 GB; of a GGUF 1.9 GB, MXFP8) in pinned host "
        "memory, copied a layer ahead and widened to BF16 on the GPU, `fp8` and `bf16` keep the same matrices in "
        "VRAM: the same output and speed (a 1036x1036 image, 1,369 tokens: 175 ms); its workspace (0.58 GiB) is its "
        "own. NemoChonk Nano (images, no videos): `disk` reads its tower (3.3 GB) from the checkpoint for each image (0.3-0.7 s from the page cache or a fast SSD, about 3 s from a slow one) and keeps nothing in memory; `host` keeps it in pinned host memory; `off`"),
    "model.lora": (
        "LoRA adapters ([LoRA adapters](models/README.md#lora-adapters)), computed beside the quantized weights: "
        "`ORG/NAME[@REVISION]` of a Hugging Face repository, with `:FOLDER` or `:FILE` when it has several, the folder "
        "of a PEFT adapter (`adapter_config.json`, `adapter_model.safetensors`) or a `.gguf` adapter. `*SCALE` after "
        "one multiplies its effect (`org/adapter*0.5`); several are separated by commas and add up. They apply to "
        "every request, and take VRAM from the KV pool. The download script and the Windows package fetch them with the model"),
    "model.ple_table": (
        "the file Qwen4-35B-A3B's n-gram table (per-layer token embedding, PLE: 160 million rows of 128) is taken from "
        "instead of the model's own, to run a small quantization of the model with a finer table, or a model published "
        "without one ([Another n-gram table](models/qwen4-35b-a3b.md#another-n-gram-table)). "
        "`ORG/NAME[@REVISION]:QUANT`: a repository of tables (`banyohavlusu23/Qwen4-35B-A3B-PLE-Q8_0-GGUF:Q8_0`), or the "
        "table of a model's quantization (`unsloth/Qwen4-35B-A3B-GGUF:UD-Q6_K`); without `:QUANT`, the repository's only "
        "one. Or the path of a `.gguf` file. Types: IQ4_NL, Q5_0, Q5_1, Q8_0, F16 and BF16. The download script and the "
        "Windows package fetch it with the model, and leave out a model's own table in a second file"),
    "model.mmproj": (
        "A GGUF of any model: the mmproj GGUF of the vision tower (images and videos; `VISION`), BF16. Default: "
        "the first `mmproj*.gguf` by name next to the model GGUF or in its parent directory (unsloth's "
        "`mmproj-BF16.gguf` at the repository's root)"),
    "model.served_model_name": (
        "The model's id: in `/v1/models`, in requests and in responses. Default: the profile's name. With "
        "`server.model_switch` each profile needs its own; upper and lower case are the same. The variable is for the "
        "profile the settings choose, not for the others"),
    "model.aliases": (
        "Other names a request may give this model with `server.model_switch`, for clients that send a fixed name, such as "
        "`[\"claude-opus-4-8\"]`; the response has the id. Each is one profile's"),
    "engine.kv_dtype": (
        "`nvfp4`, `fp8k_nvfp4v`, `fp8`, for Muse Glimmer also `int8`, or a 16-bit type: `bf16`, for Qwen4-35B-A3B `fp16`. Qwen4-35B-A3B (its "
        "sparse-attention KV; no BF16: `bf16`, the name of `fp16` up to v0.15.0, is read as `fp16` with a note in the log): its quality gate against llama.cpp (KL of prefill / decode tail) is 0.050 / 0.029 "
        "with FP16, 0.053 / 0.033 with FP8, 0.061 / 0.036 with `fp8k_nvfp4v` and 0.068 / 0.044 with NVFP4, so FP8 is "
        "its default; contexts on a 32 GB card with the GGUF, `PREFILL_CHUNK=2048` (the default 5376 holds less: 223,232 with FP8), `MAX_SEQS=4`, the vision tower and the server's drafter (DFlash "
        "2) and FP8 indexer keys (`QWEN4_IDX_DTYPE`): 148,480 (FP16) and the full 262,144 with FP8, `fp8k_nvfp4v` or "
        "NVFP4 (`MAX_SEQS=8`: 132,096 FP16, 243,712 FP8, 262,144 NVFP4), and FP8 / NVFP4 prefill about 4% faster than "
        "FP16. Qwen3.8-27B: `fp8k_nvfp4v` stores K in FP8 and V in NVFP4 (25 KiB per token): with the GGUF weights "
        "about half NVFP4's error (perplexity +0.44% against +0.63% for NVFP4 and +0.36% for FP8, KL 0.0074 to the "
        "BF16 original like FP8's) and 376,256 tokens at 262K (434,048 with `gdnfp4`; PK-7). NVFP4 holds about 1.7x "
        "the tokens of FP8 (589,888 against 339,968 at 262K with gdnfp4), prefills as fast or faster (+1 / +6 / +9% "
        "at 19K / 73K / 194K, P7-8), and costs a little KL against the BF16 original (0.0470 against 0.0445 with FP8 "
        "KV, both measured with the one-term `lm_head`); GSM8K, the Japanese set and needle retrieval are the same. "
        "BFCL `parallel` is about 3 points lower than FP8 on short prompts and the same after 32K / 96K of agent "
        "context (P4-11, P7-8, P7-9). NemoChonk Nano: `fp8` (the format the release is trained with, the default), "
        "`fp8k_nvfp4v` or `nvfp4`, no `bf16`: 5.7 / 4.7 / 3.7 KiB per token, and what the KV cache leaves free holds "
        "more experts (`nvfp4` frees 2 GiB at 1M tokens). Muse Glimmer 1.5 30B: the type of its 13 global layers "
        "(the sliding ones are BF16): `int8` (the default), `fp8`, `fp8k_nvfp4v`, `nvfp4` or `bf16`, 6.7 / 6.5 / 5.1 / 3.7 / 13 "
        "KiB per token; `int8` (a scale per 128 values) is more accurate than FP8 and faster, for 3% fewer tokens; `fp8k_nvfp4v` holds 1.28 times the tokens of FP8 and prefills nearly as fast, `nvfp4` holds 1.78 "
        "times and prefills long contexts about 30% slower (KL to SGLang 0.0434 / 0.0458 against 0.0425)"),
    "engine.max_tokens": (
        "Context limit of one request (at most 262,144; Muse Glimmer and NemoChonk 1,048,576; Qwen4-35B-A3B 1,048,576, past what the VRAM holds with "
        "`QWEN4_KV_RAM_GIB`). If the KV pool cannot hold it, `MAX_TOKENS_FIT` lowers it; the value in effect is in "
        "the startup log (`max_tokens ... lowered to`) and in `/v1/models` (`max_model_len`)"),
    "engine.max_tokens_fit": (
        "1: start with `MAX_TOKENS` lowered to what the KV pool holds (a multiple of 1,024). 0: fail to start "
        "instead (the service then restarts every 60 s). The engine library (`q27lib.Engine`) defaults to 0"),
    "engine.max_seqs": (
        "Requests the engine can run at once (Qwen3.8-27B and Muse Glimmer 1–16, Qwen4-35B-A3B 1–32, "
        "NemoChonk 1–8); more wait in a queue. Qwen3.8-27B decodes up to 16 together with DSpine, and 8 with DFlash2 or the BF16 KV "
        "cache, which take turns then. How many actually run is decided while "
        "running (`ADMIT_KV`, `MIN_SEQ_TPS`, `target_seqs` of the admin API). Each request beyond the first has a "
        "189.6 MiB parking area at the top of the KV pool, lent to the KV cache while unused (P7-13), so "
        "`MAX_SEQS=8` costs about 0.25 GiB of fixed per-request buffers. KV pool with gdnfp4, NVFP4 KV and DFlash2: "
        "620,096 tokens with 4, 605,504 with 8 (DSpine's tables take about 3,600 tokens of it: 601,856 with 8)"),
    "engine.vram_budget_gib": (
        "VRAM budget and the margin kept free for the display driver. The budget is never above the automatic one "
        "(free − margin, at most 30.3 GiB for the process): beyond it the driver moves memory to system RAM without "
        "an error, about 7 times slower. A higher `VRAM_BUDGET_GIB` is lowered, with a line in the log"),
    "engine.min_kv_tokens": (
        "Do not start the engine if the KV pool would hold fewer tokens (other programs are using the GPU, or a low "
        "budget). 0: start with the KV pool that fits ([Too little VRAM](#too-little-vram))"),
    "engine.kv_pool_tokens": (
        "KV cache in VRAM for all requests and the prefix cache together, in tokens; `MAX_TOKENS` is the limit of one "
        "request. Qwen3.8-27B: 0 = all the VRAM budget leaves; when set, it is the KV cache with every parking area in "
        "use, and the pool is that plus the parking areas (P7-13). Muse Glimmer: 0 = all the VRAM budget leaves. NemoChonk "
        "Nano: 0 = `MAX_TOKENS` and 32,768 more; less than `MAX_TOKENS` counts as that. Each 131,072 tokens take 0.6 to "
        "0.7 GiB of VRAM in FP8, and as much more of the experts goes to host RAM. Worth raising when several long "
        "requests, such as a coding agent's subagents, run at the same time; those that wait for their turn only need "
        "`QJET_KV_RAM_GIB`"),
    "engine.prefill_chunk": (
        "Prefill chunk in tokens (Qwen3.8-27B: 8,192 is only 2.5% faster at 32K and needs 4x the activations, P5-4). "
        "Qwen4-35B-A3B: 4,096 takes 4% more energy a token than 5,376, and at the power limit that much more time; "
        "6,784 takes 1% less for 0.3 GiB more VRAM; beside other requests, or with images, it runs 2,048 at a time. "
        "NemoChonk Nano: the most tokens of a pass, in which every expert in host memory is copied to the GPU once at "
        "most; the engine halves it while host memory is short (the log says so), and a prompt with images, or beside "
        "other requests, runs 4,096 at a time"),
    "engine.state_host_cache": (
        "GiB of pinned host memory for prefix-cache checkpoints (4 = 21 checkpoints of Qwen3.8-27B, 46 of "
        "Qwen4-35B-A3B; 0 disables the cache; the server sets 4 when unset, the engine library defaults to 0). The "
        "slots are not allocated at startup (pinning 4 GiB takes about 1.8 s on WSL2): one by one while the server "
        "is idle, or when a checkpoint needs one, while that leaves `QJET_RAM_RESERVE_GIB` of RAM available (with less, "
        "the cache does with the slots it has)"),
    "engine.checkpoint_interval": (
        "Distance between checkpoints inside a long prompt (a multiple of 64; 0: none inside it, only those at the "
        "messages' boundaries and at its end)"),
    "engine.ckpt_min_gap": (
        "Tokens at least between the checkpoints of a prompt (0: all are saved). A turn of an agent saves up to four "
        "within a few hundred tokens of the prompt's end, and with many agents they push each other's out of "
        "`STATE_HOST_CACHE`. With `1024` a prompt keeps those of the system prompt, of a prefix shared with another "
        "request and its last one (or the end of a document followed by a question), and the others only that far "
        "from them; a retried or edited last message then runs up to that many tokens more. Worth setting when "
        "`q27:prefix_cache_evictions_total` rises quickly with 8 or more agents"),
    "engine.act_a4x2": (
        "Values: `1` / `all`, `2` / `decode`; empty, `0` or `off`: one term. Quality mode: two-term NVFP4 "
        "activations (W4A4x2: the quantization of the activation plus that of what it left, one global scale) into "
        "every NVFP4 layer GEMM, not only the `lm_head`. The weights stay as they are; the activations are where "
        "most of the distance to the BF16 original comes from. `1`: every GEMM. Prefill runs each GEMM twice (and "
        "the MLP without the fused gate \\| up kernel): about -45% at 19K and -39% at 73K tokens. Decode and "
        "verify-sized GEMMs (up to 64 rows: one sequence's verify and batched steps) run the two terms as one GEMM "
        "of twice the rows, reading the weights once, that sums each token's two terms: -1.3% without a draft, -3 to "
        "-4% with DSpine (steps +5 to 11%, partly won back by a longer acceptance); 1 / 4 / 8 concurrent requests "
        "(DSpine, `bench_concurrent.py` reason) -1% / -5 to -8% / -13%. `2`: only the decode / verify-sized GEMMs "
        "(64 rows or fewer); prefill as by default. On the golden prompts against the BF16 original (`golden "
        "compare` with the original first, `gdnfp4`, NVFP4 KV), KL 0.0570 -> 0.0321 with `1` (top-1 87.9 -> 90.9%); "
        "on 128 decoded positions per prompt 0.0558 -> 0.0326 (`1`) / 0.0360 (`2`). Same KV capacity (about 30 MB "
        "more activations). Speculative (chains) and plain greedy decoding stay identical. Read at startup of the engine: the "
        "stats page's [Start settings](#start-settings) (`act_a4x2`) change it with a restart of the engine"),
    "engine.deterministic": (
        "Bit-identical output. By default a request decoding alone verifies a best-first tree of 16 rows (DSpine with "
        "FP8 / NVFP4 KV, `Q27_SPEC_TREE`), and while it copies the context, steps extended by a lookup continuation "
        "(`Q27_SPEC_EXTEND`); their attention sums its keys in another order than plain decoding, while "
        "steps shared with other requests verify chains. So the default guarantees the output distribution of plain "
        "decoding, and the same output for the same settings, seed and concurrency (e.g. a request running alone); "
        "greedy output can differ from plain decoding's, and a request's output can depend on the other requests "
        "running at once. `true`: chains only, every step bit-identical to plain decoding, alone or batched, with or "
        "without a draft, so the same prompt, settings and seed give the same tokens whatever else runs (DSpine about "
        "8% slower: [Q27_SPEC_TREE](#other-variables); a file rewrite 1.4 to 2.2 times slower: "
        "[Q27_SPEC_EXTEND](#other-variables))"),
    "engine.image_max_pixels": (
        "Images are resized to at most this many pixels (2048x2048 = 4,096 tokens, 370 ms in the vision tower; Muse "
        "Glimmer: also at most its processor's 4,096 tokens of 28x28 pixels)"),
    "engine.image_tokens": (
        "Rows of the image table (embeddings in pinned host memory, 10 KiB per token: 160 MiB). Not a limit on a "
        "request's images: the table holds the images near one prefill call (two prefill chunks and the largest "
        "image at each end), reusing the rows of those the prompt has passed. An image larger than the table: HTTP "
        "400. Unset or empty: 16,384, or what `PREFILL_CHUNK` and `IMAGE_MAX_PIXELS` need when that is more"),
    "engine.video_max_tokens": (
        "Tokens of a video at most (the pixels of all its sampled frames together, 2,048 per token; the checkpoint's "
        "`size.longest_edge`), besides the time stamps of its pairs. A pair of frames takes at most 768 tokens all "
        "the same, so a video of up to 16 pairs (16 s at 2 frames per second) keeps its size; longer ones get larger "
        "frames. A request's `mm_processor_kwargs.size.longest_edge` replaces it for that request ([Long "
        "videos](#long-videos)). Muse Glimmer: not used (a pair takes at most 256 tokens, the video at most "
        "`VIDEO_MAX_FRAMES` frames)"),
    "engine.video_max_frames": (
        "Frames sampled from a video at most (2 per second until then), and the most a request's `num_frames` / "
        "`min_frames` / `max_frames` may ask for (Muse Glimmer: the checkpoint's 600, 300 pairs of at most 256 "
        "tokens)"),
    "engine.idx_dtype": (
        "the sparse attention's indexer keys in the KV cache: `fp8` (raw keys E4M3, the pooled keys of 4 tokens "
        "BF16; 192 bytes per token and layer, the server's default), `bf16` (both BF16, 320 bytes) or `fp32` (640 "
        "bytes, the library's default). The raw keys only feed the pooled ones (mean, RMSNorm, RoPE), which score "
        "the groups each token attends. Quality gate with FP8 KV (KL of prefill / decode tail against llama.cpp): "
        "0.0525 / 0.0329 with `fp32`, 0.0528 / 0.0342 with `bf16`, 0.0532 / 0.0339 with `fp8`; the same prefill and "
        "decode speeds; 16 needles at 251K tokens: 14 found with `fp32` and `fp8`, 16 with `bf16`"),
    "engine.ple_io": (
        "where the n-gram table's rows come from. `ram`: the whole table (11.5 GB; 15.4 GB for `UD-Q5_*`, 21.8 GB "
        "for `UD-Q6_*` and `Q8_0`) in pinned host memory, read by "
        "the GPU over PCIe. `ssd` (default: host RAM is better spent on `QWEN4_EXPERTS_RAM_GIB`): the table stays in "
        "its file and the 16 rows a token needs are read on demand (around the OS's file cache: Linux `O_DIRECT` "
        "with kernel AIO; Windows `FILE_FLAG_NO_BUFFERING` with IoRing for a step's rows, overlapped reads on a "
        "completion port where IoRing is missing, and threads for a prompt's rows read ahead), for hosts with less "
        "RAM: the process then needs about 0.7 GB of host RAM instead of 12 GB. A GPU kernel hands each forward's "
        "row ids to a host thread through mapped memory and waits for the rows (no host callback), behind the "
        "embedding and the first layer. The outputs are identical to `ram`. RTX 5090 at 400 W: Windows native with "
        "the table on an NVMe drive, decode 2–3% slower (16 rows take about 0.11 ms), the first prefill of a 16K "
        "prompt 11% slower (13,300 against 14,900 tokens/s; rows of the next chunks are read ahead), a repeated one "
        "5%; under WSL2 with the table on the Linux file system (a virtual disk, 16 rows 0.3–0.4 ms), decode 5–9% "
        "and the first prefill 19% slower. From a Windows drive under WSL2 (`/mnt/d`, virtiofs) random reads are "
        "about a quarter as fast, so keep the table on the Linux file system for long prompts. A failed read of the "
        "file ends the engine process (the server restarts it)"),
    "engine.experts_ram_gib": (
        "GiB of routed experts kept in pinned host memory instead of VRAM (0: none), which leaves that much more "
        "VRAM for the KV cache (`MAX_TOKENS_FIT`). The least used experts go first, by a routing calibration built "
        "into the library (decode of chat, code, structured output and prose, English and Japanese); the MoE kernels "
        "read an expert in host memory over PCIe themselves (the same kernels and arithmetic: the outputs are "
        "identical to keeping every expert in VRAM). The experts total 19.9 GiB (1.8–2.1 MiB each). RTX 5090 at 400 "
        "W, WSL2, static placement: with 2 GiB decode 2% and DFlash 2 steps 3–11% slower; with 4 GiB decode 2–5%, "
        "DFlash 2 12–33% and four requests 34% slower, prefill 3%; with 8 GiB decode 12–20%, DFlash 2 54–78% and "
        "prefill 24% slower (a speculative verify reads 24–106 experts per layer, so it reaches the ones in RAM more "
        "often). Needs `QJET_RAM_RESERVE_GIB` of RAM left"),
    "engine.experts_adapt": (
        "`libqwen4.so` with `QWEN4_EXPERTS_RAM_GIB`: move experts between VRAM and host memory as the routing "
        "changes: decode and verify assignments are counted on the GPU, and periodically the most used experts in "
        "RAM of a layer swap places with its least used ones in VRAM (decayed counts), between steps (the outputs "
        "stay identical). A request's own speculative steps swap up to 32 experts every step (their few experts a "
        "layer follow the text, so a larger budget pays); plain decode and batched steps of several requests up to "
        "16 every 2 steps (the requests' union is wide: more swaps only churn). `0`: the static placement only; "
        "`every:swaps` sets both, `every:swaps:every:swaps` the single request's then the others' (default "
        "`1:32:2:16`). RTX 5090 at 400 W, WSL2, DFlash 2 steps of one request vs all in VRAM: with 4 GiB in RAM "
        "7–13% slower (static placement 12–33%), with 8 GiB 12–37% (static 54–78%); four requests batched: 29% and "
        "72% (static 34%, 79%). After the topic changes, a request's speed drops below the static placement's for "
        "the first ~100 tokens and catches up within ~300–500. The copies run beside the steps "
        "(`QWEN4_EXPERTS_SWAP_ASYNC`, see Other variables)"),
    "engine.experts_stage": (
        "`libqwen4.so` with `QWEN4_EXPERTS_RAM_GIB`: a forward of at least this many tokens (a prefill chunk) copies "
        "each layer's experts in host memory into one of two VRAM buffers (the size of the largest layer's share) on "
        "a copy stream while the layer before runs, instead of reading them over PCIe inside the GEMMs (the same "
        "kernels: identical outputs). `0`: never. Unset: 8 tokens per MiB of the average layer's share (1638 tokens "
        "with 8 GiB in RAM, 819 with 4), where the copy starts to hide behind the GEMMs; shorter forwards would copy "
        "experts they do not use. RTX 5090 at 400 W, WSL2, 4096-token chunks: 16K prefill with 8 GiB in RAM 12.4K → "
        "16.0K tokens/s (all in VRAM: 16.5K), with 4 GiB 16.0K → 16.2K"),
    "engine.experts_lend_gib": (
        "GiB of VRAM experts the KV pool may borrow (0: none). The pool starts at what the free VRAM holds "
        "(`MAX_TOKENS` at most) and, when it runs out of pages, grows past it: prefix-cache checkpoints go to host "
        "RAM first (`QJET_KV_RAM_GIB`), then the pool grows into free VRAM, then checkpoints are dropped, then the "
        "prefill staging buffers of `QWEN4_EXPERTS_STAGE` are lent (prefill then reads the experts in RAM over "
        "PCIe), and only then the least used experts move (64 MiB at a time) to pinned host memory and lend their "
        "VRAM: experts are lent for the running and parked requests, not to keep the prefix cache. At a reset, pages "
        "only checkpoints hold move down into free ones, the free pages at the top are unmapped, the most used "
        "experts in RAM come back, and then the staging buffers. `MAX_TOKENS` may then be more than fits at the "
        "start. Outputs stay identical (the same kernels read the experts and the KV wherever they are). Without "
        "`QWEN4_EXPERTS_RAM_GIB` the experts keep their own layout (each layer's experts renumbered by how often the "
        "calibration uses them, so the least used are at the ends of the tensors): a layer reads them directly, as "
        "without lending, while none of its experts is lent, so lending costs no speed until it is used (RTX 5090, "
        "WSL2: the same decode speed as without it) and no VRAM; lending unmaps 2 MiB pages of the least used "
        "experts, and the layers they belong to then read their experts through pointer tables, and "
        "`QWEN4_EXPERTS_ADAPT` swaps the hot ones back in matrix by matrix; a layer with nothing lent any more puts "
        "its experts back in place and reads them directly again. The load takes about 3 s more. With "
        "`QWEN4_EXPERTS_RAM_GIB` the VRAM experts are packed in 64 MiB chunks instead (the least used together; "
        "about 270 MiB unused at the chunks' ends) and every layer reads pointer tables already. The speed with some "
        "lent is about that of as many GiB in RAM (RTX 5090: 0.5 GiB lent 938 / 1119 tokens/s for DFlash 2 one / "
        "four sequences vs 1 GiB in RAM 943 / 1121; 3.5 GiB lent 765 / 826 vs 4 GiB in RAM 834 / 794). Needs CUDA "
        "virtual memory management (`QJET_KV_VMM` not `0`; WSL2 and Windows). `cache_stats` / the stats count the "
        "pages the pool can still grow by as free; the stats page shows the KV pool as mapped now, what it may still "
        "grow by, and the experts lent"),
    "engine.kv_ram_gib": (
        "GiB of pinned host memory the QSA KV pool may go on into once the VRAM (and `QWEN4_EXPERTS_LEND`) is used "
        "up, so `MAX_TOKENS` can be more than the VRAM holds (Qwen4-35B-A3B's native context is 1,048,576 tokens; "
        "with FP8 KV about 12 to 15 KB a token in RAM, by the indexer key type). The pool takes these pages last, "
        "1024 pages (65,536 tokens) at a time, and gives them back at a reset when they are free. A host page keeps "
        "its K, V and raw indexer keys in RAM, mapped at the same kind of address as the VRAM pages (CUDA virtual "
        "memory with host-located memory), so the kernels and the page tables do not change and outputs stay "
        "identical; its pooled indexer keys, which the selection reads for every group on every token, stay in VRAM "
        "(about 0.7 KB a token, taken at load for the whole range). Decoding reads the 512 selected groups of each "
        "layer over PCIe directly (RTX 5090, WSL2: 146K tokens with 111K of them in RAM decode at 162 tokens/s "
        "against 173 with all in VRAM). Prefill (forwards of more than 16 rows) copies the sequence's host pages of "
        "each attention layer into a VRAM staging range (one layer's K and V for as many pages as one sequence may "
        "have in RAM, taken at load: about 1 GiB for 1M tokens with FP8 KV) and reads them there; the pages written "
        "before the forward are copied while the layers before the attention layer run (prefill 10.3 s against 10.1 "
        "s at 146K; 1,002,390 tokens in 127 s, all 8 needles found, decoding at 107 tokens/s without speculation). "
        "`QWEN4_KV_STAGE_MIB` makes the range smaller: a prefill layer then stages the pages its rows select most "
        "and reads the others over PCIe, which is much slower (146K: 64 MiB 67 s, 16 MiB 170 s). Needs CUDA virtual "
        "memory management (`QJET_KV_VMM` not `0`). Read at startup"),
    "engine.kv_stage_mib": (
        "`libqwen4.so`, with `QWEN4_KV_RAM_GIB`: MiB of VRAM for the prefill staging range (unset: as many pages as "
        "`MAX_TOKENS` may put in host RAM; see `QWEN4_KV_RAM_GIB`). Read at startup"),
    "engine.ckpt_kv_ram_gib": (
        "Pinned host memory (GiB, allocated as needed) for the KV of conversations that wait, and of requests suspended "
        "for others; 0: none. When the KV pool runs out of pages, those that only prefix-cache checkpoints hold move to "
        "host RAM, the least recently used ones first, instead of the checkpoints being dropped; a request that resumes "
        "one copies them back (the outputs are the same). 4 GiB hold about 230,000 tokens with Qwen3.8-27B (NVFP4), "
        "350,000 with Qwen4-35B-A3B (FP8), 630,000 with Muse Glimmer (INT8) and 740,000 with NemoChonk Nano (FP8); a "
        "beginning that conversations share counts once. Needs `STATE_HOST_CACHE`, which also limits the number of "
        "checkpoints. Without free host memory the engine does with less"),
    "engine.cache_disk_gib": (
        "GiB on disk for the prefix cache ([Prefix cache on disk](#prefix-cache-on-disk)): the engine writes its "
        "checkpoints when it stops, and the next one with the same weights and settings resumes conversations from "
        "them. The files hold the text of the prompts and answers. 0: off. Needs `STATE_HOST_CACHE`"),
    "engine.cache_disk_dir": (
        "Folder of the files of `QJET_CACHE_DISK_GIB`; a relative path starts at the folder of `qjet.toml`. With "
        "Docker, a path in the container (the default is in `./config`, which compose.yaml mounts)"),
    "scheduler.admit_kv": (
        "1: a waiting request starts only when the KV pool can take it: free pages plus pages held only by "
        "prefix-cache checkpoints must cover the remaining prompts of the running requests, `KV_RESERVE_TOKENS` of "
        "output per request, and one more parking area. With nothing running a request always starts. 0: start by "
        "count only (a request that later runs out of KV is suspended)"),
    "scheduler.kv_reserve_tokens": (
        "Output tokens per request that `ADMIT_KV` keeps room for (or the request's remaining `max_tokens`, if "
        "smaller)"),
    "scheduler.min_seq_tps": (
        "Lower bound of tokens per second per request; 0 disables it. Another request does not start if it would "
        "push each below this. The prediction uses the measured speed at each number of running requests (decode "
        "turns, about the last 10 s); unmeasured counts are scaled from smaller ones by the step time"),
    "scheduler.decode_share": (
        "Seconds of decoding given to running requests per second of prefill, so output does not stall during a long "
        "prefill"),
    "scheduler.sched_quantum_ms": (
        "Length of a decode turn (with `BATCH_DECODE=0`, the interval between requests' turns; a switch costs about "
        "1 ms)"),
    "scheduler.batch_decode": (
        "1: requests in decode advance together in one batched speculative step (P6-10; about 2.3x aggregate at 4 "
        "requests; each request's tokens are the same as alone). 0: requests take turns"),
}
