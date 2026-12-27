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

// The model's name in an API request (Claude Code's ANTHROPIC_MODEL and so on): the preset's, else the model's default
// (the settings' row of model.served_model_name).
export const apiName = (changes, settings) => valueOf("model.served_model_name", changes, settings?.values)
  || settings?.rows?.find(r => r.key === "model.served_model_name")?.default || "qjet";

// The checkpoint the first run starts with: the default one, or where this PC has too little memory for it (fit: only
// models whose experts are split have one) the first listed that runs here. A checkpoint in the folder goes first.
export function startCheckpoint(model) {
  const c = defaultCheckpoint(model), runs = k => k.fit?.ok !== false;
  if (runs(c)) return c;
  const others = model.checkpoints.filter(runs);
  return others.find(k => k.present) || others[0] || c;
}

// The sizes of the models' default checkpoints, for the first run's text: [smallest, largest] GB.
export function sizeRange(models) {
  const gb = (models || []).map(m => defaultCheckpoint(m)?.size_gb).filter(Boolean);
  return gb.length ? [Math.floor(Math.min(...gb)), Math.ceil(Math.max(...gb))] : null;
}
