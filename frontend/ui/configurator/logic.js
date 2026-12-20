// The settings' logic, without the page: pure functions of the data the API returns (tests: frontend/tests/configurator_logic.test.mjs).

export const defaultCheckpoint = model => model.checkpoints.find(c => c.default) || model.checkpoints[0];

// A setting's value as the page shows it: a change not saved yet, else the preset's.
export const valueOf = (key, changes, saved) => (key in changes ? changes[key] : saved?.[key]);

export const contextChoices = model => [32768, 131072, 262144, ...(model.max_tokens > 262144 ? [model.max_tokens] : [])];
export const seqChoices = model => [1, 2, 4, 8, 16, 32].filter(n => n >= model.max_seqs[0] && n <= model.max_seqs[1]);

// The choices of a segmented control with the value set by hand (in the file or the full list) when it is none of
// them: [{value, label, custom}], so the control shows what is set rather than nothing.
export function withCustom(choices, value, label) {
  const out = choices.map(v => ({value: v, label: label(v)}));
  if (value != null && !choices.includes(value)) out.push({value, label: `Custom: ${label(value)}`, custom: true});
  return out;
}

// The first screen ("what you want") read from the settings ...
export function want(model, changes, saved) {
  const v = key => valueOf(key, changes, saved);
  const a4x2 = v("engine.act_a4x2");
  return {
    ctx: v("engine.max_tokens") ?? model.max_tokens,
    seqs: v("engine.max_seqs") ?? model.max_seqs[1],
    images: (v("model.vision") ?? "host") !== "off",
    quality: a4x2 == null || a4x2 === "off" ? false : a4x2 === "all" ? true : a4x2,  // (another mode: as it is)
  };
}

// ... and written back to them. A context longer than what fits in VRAM keeps the KV cache and some experts in host
// RAM (the values of the shipped 1M preset, qwen4-35b-1m).
export function wantValues(model, w) {
  const out = {
    "engine.max_tokens": w.ctx,
    "engine.max_seqs": w.seqs,
    "model.vision": w.images ? null : "off",
  };
  if (model.quality_mode) out["engine.act_a4x2"] = w.quality === true ? "all" : w.quality || null;
  if (model.host_ram && model.vram_max_tokens) {
    const big = w.ctx > model.vram_max_tokens;
    out["engine.kv_ram_gib"] = big ? 12 : null;
    out["engine.experts_ram_gib"] = big ? 3 : null;
  }
  return out;
}

// One choice changed: only the settings it changes, so values set by hand for the others stay.
export function wantChange(model, w, name, value) {
  const before = wantValues(model, w), after = wantValues(model, {...w, [name]: value});
  return Object.fromEntries(Object.entries(after).filter(([k, v]) => before[k] !== v));
}

export const needsHostRam = (model, ctx) => !!(model.host_ram && model.vram_max_tokens && ctx > model.vram_max_tokens);

// The quality mode is for the NVFP4 weights only, not a GGUF ("repo:QUANT" or a .gguf file: config.py's rule).
export const isGguf = weights => String(weights ?? "").includes(":") || String(weights ?? "").endsWith(".gguf");

// A setting means something only when another has a value (catalog.py's `requires`).
export function requiresMet(row, values) {
  if (!row.requires) return true;
  return Object.entries(row.requires).every(([key, wanted]) => {
    const v = values[key];
    if (wanted === ">0") return v != null && Number(v) > 0;
    if (String(wanted).startsWith("!")) return String(v ?? "") !== String(wanted).slice(1);
    return String(v) === String(wanted);
  });
}

// The changes that differ from the saved values (null: back to the default).
export function changed(changes, saved) {
  const out = {};
  for (const [key, v] of Object.entries(changes)) {
    const was = saved?.[key];
    if (v === null ? was != null : v !== was) out[key] = v;
  }
  return out;
}

// What applying the changes takes: "now", "engine" (it reloads) or "server" (it restarts).
const ORDER = {now: 0, engine: 1, server: 2};
export function effect(keys, rows, base = "now") {
  return keys.map(k => rows.find(r => r.key === k)?.apply || "engine")
    .reduce((worst, a) => (ORDER[a] > ORDER[worst] ? a : worst), base);
}

// A setting's value from the text of its input.
export function parse(row, text) {
  if (text === "" || text == null) return null;
  if (row.kind === "bool") return text === "true";
  if (row.kind === "int") return Number.isNaN(parseInt(text, 10)) ? null : parseInt(text, 10);
  if (row.kind === "float") return Number.isNaN(parseFloat(text)) ? null : parseFloat(text);
  return text;
}

// A Hugging Face repository from what was pasted (a URL or "owner/name").
export const repoOf = text => String(text ?? "").trim().replace(/^https?:\/\/(www\.)?(hf\.co|huggingface\.co)\//, "")
  .replace(/\/(tree|blob)\/.*$/, "").replace(/\/+$/, "");

// The model's name in an API request (Claude Code's ANTHROPIC_MODEL and so on) when the preset sets none
// (model.served_model_name's defaults).
export const API_NAME = {qwen3_5: "qwen3.8-27b", qwen4_moe: "qwen4-35b-a3b", muse_glimmer: "muse-glimmer-1.5-30b"};
