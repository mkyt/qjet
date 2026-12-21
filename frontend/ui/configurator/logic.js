// The settings' logic, without the page: pure functions of the data the API returns (tests: frontend/tests/configurator_logic.test.mjs).

export const defaultCheckpoint = model => model.checkpoints.find(c => c.default) || model.checkpoints[0];

// A setting's value as the page shows it: a change not saved yet, else the preset's.
export const valueOf = (key, changes, saved) => (key in changes ? changes[key] : saved?.[key]);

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
