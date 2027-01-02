# API and clients

The server speaks OpenAI's chat completions, completions and Responses APIs and Anthropic's messages API on
http://127.0.0.1:8000, with all models.

## Clients

- **OpenAI-compatible** (chat completions, completions, Responses): base URL `http://127.0.0.1:8000/v1`, any API key,
  model: the name of the [profile](configuration.md#settings-files-and-profiles) in use, such as `qwen3.8-27b-nvfp4`
  (`GET /v1/models` has it). By default the server takes any model name and answers with the model it runs; it can also
  [switch to the model a request names](configuration.md#switching-models-by-request), and then a name it does not know is a 404. Reasoning comes back in both `reasoning_content` and `reasoning`; [`reasoning_effort`](#reasoning-effort) and
  `chat_template_kwargs.enable_thinking` are honored.
- **Anthropic-compatible** (messages, count_tokens), e.g. Claude Code:
  `ANTHROPIC_BASE_URL=http://127.0.0.1:8000`, `ANTHROPIC_MODEL` and `ANTHROPIC_DEFAULT_HAIKU_MODEL` (the small, fast
  model) with the name of the profile in use, and `CLAUDE_CODE_MAX_CONTEXT_TOKENS` with its context, such as `262144`.
  The configurator's last step shows these lines for your settings, and Codex's.
- **Codex** (Responses API): a provider with `base_url = "http://127.0.0.1:8000/v1"` and `wire_api = "responses"`.
- **Responses that continue one another:** `previous_response_id` puts the input and output of that response and those
  before it, reasoning included, in front of the new `input` (`instructions` and `tools` are the request's own, as with
  OpenAI), and an `item_reference` stands for an output item. The server keeps responses unless `store` is `false`, in
  memory only: up to 256 MB, the least recently used ones going first, and until it stops; an id that is gone is a 400.
  `GET` and `DELETE /v1/responses/{id}` return and forget one. `conversation` is not supported.
- Send the previous turns' reasoning back: the chat template renders it, and the prefix cache only hits when it is there.
- Special tokens written in messages (e.g. `<|im_start|>` in a pasted file or a tool result) are read as text, not as
  turn markers. `/v1/completions` takes them as tokens.

## Images and videos

Images and videos as data URLs or http(s) URLs: `image_url` parts, and `video_url` parts as vLLM takes them
  (`{"type": "video_url", "video_url": {"url": "data:video/mp4;base64,..."}}`; up to 256 MB): MP4 / MOV or Matroska / WebM
  with H.264, HEVC, AV1 or VP9 (4:2:0; H.264 and HEVC also 4:2:2, HEVC 4:4:4; 8 or 10 bits), decoded on the GPU's
  video decoder (NVDEC); a phone video's rotation is applied. A video is sampled
  at 2 frames per second (4 to 768 frames) and costs at most 12,288 tokens, as the checkpoint's processor does it
  with qwen-vl-utils' per-frame cap; the model sees each second's pair of frames with its time
  ([Images and videos](architecture.md#11-vision-tower)). A request can sample otherwise with vLLM's
  `"mm_processor_kwargs": {"fps": 1}` (or `num_frames`, `min_frames`, `max_frames`, and `"size": {"longest_edge": N}`,
  the pixels of all frames together: 2,048 per token). For long videos the server can take more:
  `VIDEO_MAX_TOKENS` and `VIDEO_MAX_FRAMES` ([Long videos](configuration.md#long-videos)).

## Sampling

`temperature`, `top_k`, `top_p`, `min_p`, `presence_penalty` and `frequency_penalty` (OpenAI's, -2 to 2;
the model card suggests `presence_penalty` 1.5 for non-thinking use), and `seed` (the same seed gives the same tokens for the same settings and concurrency; with `deterministic`, also with or without speculative decoding and in any batch; without a seed Qwen3.8-27B accepts more of the sampled drafts, so several requests at once run faster: [decisions.md](decisions.md#sampling)). The penalties apply to the 64 most
likely tokens of each step. Chat completions and completions also take OpenAI's `logit_bias` (token id to -100..100, up
to 300 entries; added to the logits before everything else) and vLLM's `min_tokens` (no end of sequence before that
many tokens) and `ignore_eos` (generate to `max_tokens`; the end-of-sequence tokens count but their text is left out).
Accepted but without effect: `repetition_penalty`. `n > 1` is rejected.

## Reasoning effort

`reasoning_effort` says how much a model reasons before it answers. Each model has its own levels, and the server maps
the names that clients send to them:

| Request | Qwen3.8-27B | Qwen4-35B-A3B | Muse Glimmer 1.5 30B | NemoChonk Nano 95B A7B |
| --- | --- | --- | --- | --- |
| not set | `xhigh` | `high` | `xhigh` | `high` |
| `none`, `off` | no reasoning | no reasoning | no reasoning | `low`, hidden |
| `minimal` | `low` | `low` | `low` | `low` |
| `low` | `low` | `low` | `low` | `low` |
| `medium` | `medium` | `high` | `medium` | `high` |
| `high` | `xhigh` | `high` | `high` | `high` |
| `xhigh` | `xhigh` | `xhigh` | `xhigh` | `max` |
| `max` | `xhigh` | `xhigh` | `xhigh` | `max` |

- **All checkpoints of a model take the same values**, safetensors and GGUF. Checked with the chat templates of the
  NVFP4 checkpoints (Qwen3.8-27B: nvidia's, QUASAR, `gdnfp4`, unsloth's and two fine-tunes; Qwen4-35B-A3B: RadixArk's;
  Muse Glimmer: meta-models') and of unsloth's GGUF files of these three models. NemoChonk Nano always uses the
  server's own template. A fine-tune can come with a changed template: if that refuses a level of the table, the
  server uses the nearest level it takes.
- **What the model sees:** Qwen3.8-27B gets an instruction for `low` and `xhigh`, and none for `medium`. Qwen4-35B-A3B
  gets the level's name. Muse Glimmer gets a reasoning strength: 8, 32, 256 or 512 for `low`, `medium`, `high` and
  `xhigh`. NemoChonk Nano gets the level as a model setting; it always reasons, so with `none` it reasons at `low` and
  the server leaves that out of the answer.
- **Another value is a 400** that lists the values above.

Where a request sets it:

| API | Level | No reasoning |
| --- | --- | --- |
| Chat completions | `reasoning_effort` | `"reasoning_effort": "none"` |
| Responses | `reasoning.effort` | `"reasoning": {"effort": "none"}` |
| Messages | `output_config.effort` | `"thinking": {"type": "disabled"}` or `"output_config": {"effort": "none"}` |
| All three | `chat_template_kwargs.reasoning_effort` (wins over the fields above) | `"chat_template_kwargs": {"enable_thinking": false}` |

For requests that set neither, `reasoning_effort` under `[request_defaults]` in the
[settings](configuration.md#profile-settings) is the default. `GET /v1/models` lists a model's own levels in
`reasoning_efforts`. To cap the reasoning at a number of tokens instead, use a thinking budget.

## Thinking budget

A request can cap its reasoning; the answer follows from what was thought so far:

- **Chat completions and Responses:** `thinking_token_budget` (vLLM's name) or llama.cpp's `reasoning_budget_tokens` /
  `thinking_budget_tokens`. `-1`: no limit, `0`: an answer without reasoning.
- **Messages:** `"thinking": {"type": "enabled", "budget_tokens": N}`, or the names above.
- **Exact.** The reasoning is closed after N tokens, whatever the drafts of a step or the other requests; up to there it
  is what the request would have written without a budget. A tool choice or an output format applies after it as usual.
- `reasoning_budget_message` is written before the reasoning is closed (default: nothing). On 200 GSM8K questions with
  100 tokens to think, a sentence asking to answer now made no difference (Qwen3.8-27B 94.0 / 94.5%, Qwen4-35B-A3B
  95.0 / 94.5%).
- `max_tokens` still covers both: leave room for the answer.

## Structured output

The output follows a JSON schema, any JSON object, a regex, a choice or a grammar, by masking the
tokens the format does not allow at each step: OpenAI chat `response_format` (`json_object`, `json_schema`; enforced
whether or not `strict` is set), the Responses API's `text.format`, vLLM's `structured_outputs` (`json`, `regex`,
`choice`, `grammar` in Lark or GBNF; chat and completions) and Anthropic's `output_config.format` (or
`output_format`). With thinking on, the format applies after the reasoning; with tools and `tool_choice: auto` the
model may call a tool instead. Ask for the format in the prompt too (OpenAI requires it with `json_object`): the
masks give the form, not the content, and a model that does not know of the format may answer `{}`. NemoChonk Nano has no
answer without reasoning: with thinking off it reasons before a format or a forced call as well, and the reasoning is
left out of the answer (it counts towards `max_tokens`). A format that cannot be compiled is a 400. Grammars by
[llguidance](https://github.com/guidance-ai/llguidance); a speculative step then costs about 0.35 ms (2.5%) more.

## Tool choice

`tool_choice` forces a call in all three APIs: a named tool (OpenAI `{"type": "function", ...}`, Anthropic
`{"type": "tool", "name": ...}`) gives one call of it, any tool (`required`, Anthropic `any`) at least one call. The
server writes the start of the call into the answer (after the reasoning, with thinking on) and the model writes the
arguments. (Muse Glimmer and any tool: the output is held to a message to one of the tools instead, as in structured
output.) Responses `allowed_tools` is taken as its `mode` alone.

### Strict tools

A tool with `strict: true` (OpenAI chat: in `function`; Responses and Anthropic: in the tool) has its calls held to its
parameter schema, by the grammars of structured output: declared parameters only, the required ones always, in the
schema's order, each with a value of its schema. The request's other tools may be called with any arguments, but only by
their names. It works with every `tool_choice`; with `parallel_tool_calls: false` (Anthropic
`disable_parallel_tool_use`) the answer ends after one call. Text and reasoning before a call are free and cost nothing:
the grammar starts at the call (Muse Glimmer: at the end of the reasoning; a required call then comes at once, with no
note before it). Without `strict: true` the arguments are the model's own, as before.

A top-level string parameter is written as plain text: its `enum`, `const` and `pattern` are enforced, its length and
`format` are not, and a union of a string and other types takes any text. (NemoChonk Nano writes its arguments as one
JSON object, so all of the schema applies.) A schema that cannot be compiled is a 400.

## Logprobs

Chat completions take `logprobs: true` and `top_logprobs` (0 to 20), completions `logprobs` (0 to 20), the
Responses API `include: ["message.output_text.logprobs"]` and `top_logprobs` (0 to 20), also when streaming. The values
are the model's raw log-probabilities (before the temperature, penalties and top-k / top-p, as vLLM's default
`raw_logprobs`; a `logit_bias` is included, as in OpenAI's API). As in vLLM, chat's `logprobs.content` covers every
generated token, the reasoning and tool calls included; the Responses API's `output_text.logprobs` covers the tokens of
the message's text only. Tokens of a stop string that ends the text are left out. `bytes` holds a token's own UTF-8
bytes, which can end inside a character (its `token` then shows U+FFFD). Not for the Anthropic API.

## Stats page

http://127.0.0.1:8000/ui shows the server live: GPU utilization and power, VRAM by owner (weights, KV cache, state,
activations, CUDA runtime), each running request's context and prefill / decode speed, and a log of the requests
with their prefix-cache hits. The page also stops the engine to free the VRAM (the server stays up) and starts or
restarts it with another profile or other settings (weights, KV cache type, speculative decoding, vision tower, requests
at once, context limit, VRAM budget), showing for every choice the context it leaves before anything is loaded
([docs/configuration.md](configuration.md#start-settings)). Those last until the server restarts or the settings files
change ([Temporary settings](configuration.md#temporary-settings)); the
[configurator](configuration.md#configurator) sets them for good.

## Chat page

http://127.0.0.1:8000/chat is a simple chat page to try the model without installing a client: streaming, the
reasoning folded away, Markdown and code, images and videos (attach, paste or drop), thinking off or at a chosen
effort, and each reply's speed. Conversations stay in the browser. For more, use a full client such as Open WebUI
([docs/configuration.md](configuration.md#chat-page)).
