// The settings' logic, without the page: pure functions of the data the API returns (tests: frontend/tests/configurator_logic.test.mjs).

export const defaultCheckpoint = model => model.checkpoints.find(c => c.default) || model.checkpoints[0];

// A setting's value as the page shows it: a change not saved yet, else the preset's.
export const valueOf = (key, changes, saved) => (key in changes ? changes[key] : saved?.[key]);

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
    if (v === null ? was != null : JSON.stringify(v) !== JSON.stringify(was)) out[key] = v;
  }
  return out;
}

// What applying the changes takes: "now", "engine" (it reloads) or "server" (it restarts).
const ORDER = {now: 0, engine: 1, server: 2};
export function effect(keys, rows, base = "now") {
  return keys.map(k => rows.find(r => r.key === k)?.apply || "engine")
    .reduce((worst, a) => (ORDER[a] > ORDER[worst] ? a : worst), base);
}

// A setting's value from the text of its input (null: the default; undefined: the text is no value of its kind).
export function parse(row, text) {
  if (text === "" || text == null) return null;
  if (row.kind === "bool") return text === "true";
  if (row.kind === "list") return text.split(",").map(s => s.trim()).filter(Boolean);
  if (row.kind === "int") return Number.isNaN(parseInt(text, 10)) ? null : parseInt(text, 10);
  if (row.kind === "float") return Number.isNaN(parseFloat(text)) ? null : parseFloat(text);
  if (row.kind === "table") return parseTableValue(text);
  return text;
}

// A number of tokens as typed: "393216", "393,216", "384K", "1M" (K is 1,024); undefined: not one.
export function parseTokens(text) {
  const [, n, unit] = String(text ?? "").trim().replace(/[, _]/g, "").match(/^(\d+(?:\.\d+)?)([km]?)$/i) || [];
  return n === undefined ? undefined : Math.round(Number(n) * {"": 1, k: 1024, m: 1048576}[unit.toLowerCase()]);
}

// A table is typed as JSON; the settings file (TOML) has no null.
function parseTableValue(text) {
  const plain = v => v !== null && (typeof v !== "object" || Object.values(v).every(plain));
  try {
    const v = JSON.parse(text);
    return typeof v === "object" && !Array.isArray(v) && plain(v) ? v : undefined;
  } catch {
    return undefined;
  }
}

// A Hugging Face repository from what was pasted (a URL or "owner/name").
export const repoOf = text => String(text ?? "").trim().replace(/^https?:\/\/(www\.)?(hf\.co|huggingface\.co)\//, "")
  .replace(/\/(tree|blob)\/.*$/, "").replace(/\/+$/, "");

// The weights that what was pasted names: a name as it is (owner/name:quant), the page of a GGUF file or a Basalt pack,
// or a repository's.
export function weightsOf(text) {
  const t = String(text ?? "").trim();
  const file = t.match(/^https?:\/\/(?:www\.)?(?:hf\.co|huggingface\.co)\/([^/?#]+\/[^/?#]+)\/(?:blob|resolve)\/([^/?#]+)\/([^?#]+\.(gguf|basalt))(?:[?#].*)?$/i);
  if (!file) return /^https?:/i.test(t) || !t.includes(":") ? repoOf(t) : t;
  const [, repo, revision, path, kind] = file, name = decodeURIComponent(path);
  return `${repo}${revision === "main" ? "" : `@${revision}`}:${/basalt/i.test(kind) ? name.split("/").pop() : quantOf(name)}`;
}

// The model's id in the API (Claude Code's ANTHROPIC_MODEL and so on): the preset's own, else its name; saveAs: the
// name of the new preset that changes of a shipped one go into.
export const apiName = (changes, settings, saveAs) => valueOf("model.served_model_name", changes, settings?.values)
  || (needsName(changes, settings) && saveAs) || settings?.profile || "qjet";

// Whether saving the changes makes a new preset, which the user names (a shipped one stays as it is).
export const needsName = (changes, settings) => !!settings?.shipped && Object.keys(changed(changes, settings.values)).length > 0;

// What the folder lacks for the settings (/api/files): "download", "prepare" (only files whose bytes are in the folder
// already: the download script links them or finishes them, 0 bytes), or null.
export const missing = files => (files?.bytes ? "download" : files?.ready ? "prepare" : null);

// Why the server would not start although nothing is missing (/api/plan's problem: its own search for the files), or null.
export const unusable = (files, plan) => (!files || files.loading || files.error || missing(files) ? null : plan?.problem || null);

// Why a new preset cannot have this name (config.PROFILE_NAME; "" while there is none yet), or null.
export function presetNameProblem(name, taken) {
  if (!name) return "";
  if (!/^[A-Za-z0-9][A-Za-z0-9._-]*$/.test(name)) return "Letters, digits, '.', '-' and '_' only, starting with a letter or a digit.";
  return taken.some(t => t.toLowerCase() === name.toLowerCase()) ? "There is a preset of this name already." : null;
}

// Why a preset of the user's cannot be called `name` instead ("" while that changes nothing), or null.
export const renameProblem = (name, now, taken) => (name === now ? "" : presetNameProblem(name, taken.filter(t => t !== now)));

const FILE = /\.(gguf|basalt)$/i;

// A name for a preset of these weights, from their repository or file (ORG/NAME@REVISION:QUANT: name-quant), or null.
export function nameFor(weights, taken) {
  const w = unpinned(weights), path = /^[^:]*\.gguf$/i.test(w) || !/^[\w.-]+\/[\w.-]+(:|$)/.test(w);
  const [repo, quant] = path ? [w] : w.split(":");
  const base = repo.split(/[\\/]/).filter(Boolean).pop() || "";
  const clean = s => s.toLowerCase().replace(/[^a-z0-9._-]+/g, "-").replace(/^[^a-z0-9]+|-+$/g, "");
  const name = clean(quant ? `${base.replace(/-gguf$/i, "")}-${quant.replace(FILE, "")}` : base.replace(FILE, ""));
  return [name, clean(`${repo.split("/")[0]}-${name}`)].find((n, i) => (!i || !path) && presetNameProblem(n, taken) === null) || null;
}

// The shipped preset for weights of a model: the known checkpoint's, else that of their format (config.is_gguf).
export const presetFor = (model, weights) =>
  model.checkpoints.find(c => c.weights === unpinned(weights))?.profile
  || model.profiles[/:|\.(gguf|basalt)$/i.test(String(weights).replace(/^[a-z]:[\\/]/i, "")) ? "gguf" : "safetensors"];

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

// A name with the version (commit) it is pinned to in the settings, ORG/NAME@REVISION[:WHICH], and without one.
export const unpinned = name => String(name ?? "").replace(/^([\w.-]+\/[\w.-]+)@[\w.-]+(?=:|$)/, "$1");
export const pinned = (name, commit) => unpinned(name).replace(/^[\w.-]+\/[\w.-]+/, `$&@${commit}`);

// ---- names of other files: LoRA adapters (model.lora), an n-gram table (model.ple_table), a drafter (model.draft_model). The settings keep them as
// text, ORG/NAME[@REVISION][:WHICH][*SCALE] or a path; the page shows the parts apart: {name, which, scale}.

const REPO = /^([\w.-]+\/[\w.-]+(?:@[\w.-]+)?)(?::([^:*,]+))?$/;
const SCALE = /\*\s*([-+]?(?:\d+\.?\d*|\.\d+))$/;
const SPLIT = /-\d{5}-of-\d{5}$/;

export const isRepo = name => REPO.test(name) && !name.includes(":") && !/^\.{1,2}\//.test(name);

// The quantization a table's file is named by (ggufmeta.file_tag): the folder of a split file, else what follows the last "-".
export function quantOf(file) {
  const parts = file.split("/"), stem = parts.pop().replace(/\.gguf$/i, "");
  if (SPLIT.test(stem) && parts.length) return parts.pop();
  const words = stem.replace(SPLIT, "").split("-");
  return words.length > 2 && words.at(-2).toUpperCase() === "UD" ? words.slice(-2).join("-") : words.at(-1);
}

// The parts of what was typed or pasted as a name: a name with its file and strength, a page of Hugging Face (the
// repository's or a file's), or a path (Windows' "Copy as path" puts it in quotes). `table`: a file is named by its quantization.
export function nameParts(text, table = false) {
  let t = String(text ?? "").trim().replace(/^"(.*)"$/, "$1").trim();
  const url = t.match(/^(?:https?:\/\/)?(?:www\.)?(?:hf\.co|huggingface\.co)\/([^/?#]+\/[^/?#]+)(?:\/(?:blob|resolve|tree)\/([^/?#]+)(?:\/([^?#]*))?)?/);
  if (url) {
    const [, repo, revision, path] = url;
    let which = decodeURIComponent(path || "").replace(/\/+$/, "");
    if (/(^|\/)adapter_(model\.safetensors|config\.json)$/.test(which)) which = which.replace(/\/?[^/]*$/, "");
    if (table && which) which = which.endsWith(".gguf") ? quantOf(which) : which.split("/").pop();
    return {name: repo + (revision && revision !== "main" ? `@${revision}` : ""), which, scale: ""};
  }
  const scale = table ? null : t.match(SCALE);
  if (scale) t = t.slice(0, scale.index).trim();
  const repo = /\.gguf$/i.test(t) && table ? null : t.match(REPO);
  return {name: repo ? repo[1] : t, which: repo?.[2]?.trim() || "", scale: scale ? scale[1] : ""};
}

// What keeps an entry out of the settings, or null (an empty name: not filled in yet).
export function nameProblem(row) {
  if (/[,*]/.test(row.name + row.which)) return "a comma or an asterisk cannot be part of a name";
  if (row.which.includes(":")) return "a colon cannot be part of a file's name";
  if (!row.name && row.which) return "name the repository";
  if (row.scale !== "" && !SCALE.test(`*${row.scale}`)) return "the strength is a number, such as 0.8";
  return null;
}

export const fullName = row => row.name + (row.which && isRepo(row.name) ? `:${row.which}` : "");

export const parseLora = text => String(text ?? "").split(",").filter(t => t.trim()).map(t => nameParts(t));

export const formatLora = rows => rows.filter(r => r.name && !nameProblem(r))
  .map(r => fullName(r) + (r.scale !== "" && Number(r.scale) !== 1 ? `*${r.scale}` : "")).join(",");

export const parseTable = text => (String(text ?? "").trim() ? [nameParts(text, true)] : []);

// A DFlash 2 drafter (model.draft_model) is a repository or a folder: what follows in an address does not matter.
export const parseDraft = text => parseTable(text).map(r => ({...r, which: ""}));

export const formatTable = rows => (rows[0]?.name && !nameProblem(rows[0]) ? fullName(rows[0]) : "");
