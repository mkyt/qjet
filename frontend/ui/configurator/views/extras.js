// Files beside the checkpoint that a preset names: LoRA adapters (model.lora, a list), another n-gram table
// (model.ple_table, one) and another DFlash 2 drafter (model.draft_model, one). Each part of a name has its own field (logic.js); a name just entered is checked from its headers
// (a few MB at most), one saved before on request, and Hugging Face is searched only on request.

import {html, nothing} from "../vendor/lit-html/lit-html.js";
import {live} from "../vendor/lit-html/directives/live.js";
import {S, update} from "../store.js";
import * as api from "../api.js";
import {pill, banner, loading} from "../components.js";
import {gb, grouped, oneLine} from "../format.js";
import {isRepo, nameParts, nameProblem, fullName, parseLora, formatLora, parseTable, formatTable, parseDraft} from "../logic.js";
import {model, setValue, shown} from "../actions.js";
import {versionLine} from "./versions.js";

const KINDS = {
  "model.lora": {
    kind: "lora", parse: parseLora, format: formatLora, many: true, scale: true,
    what: "adapter", add: "Add an adapter", which: "File or folder in it", placeholder: "owner/name, or a path",
    help: "Applied to every request, beside the quantized weights; several add up. They take a little VRAM from the KV cache.",
    path: "the folder of a PEFT adapter (adapter_config.json, adapter_model.safetensors) or a .gguf adapter",
  },
  "model.ple_table": {
    kind: "table", parse: parseTable, format: formatTable, many: false, scale: false,
    what: "table", add: "Use another table", which: "Quantization", placeholder: "owner/name, or a .gguf file",
    help: "Empty: the model's own table. A small quantization of the model can run with a finer one.",
    path: "a .gguf file",
  },
  "model.draft_model": {
    kind: "draft", parse: parseDraft, format: formatTable, many: false, scale: false, which: null,
    what: "drafter", add: "Use another drafter", placeholder: "owner/name, or a folder",
    help: "Empty: the drafter tested with the model. A drafter changes the speed, not what the model writes; one trained on texts like yours may be faster.",
    path: "a folder with config.json and model.safetensors",
  },
};

const checks = {};   // "key family name" -> /api/check_extra, or {loading}
const drafts = {};   // key -> {of, text, rows}: the fields as typed (the settings keep complete entries only)
const searches = {}; // key -> {open, query, loading, results, error}

const id = (key, name) => [key, S.family, S.folder, name].join(" ");

function rowsOf(key, value) {
  const text = value ?? "", of = `${S.family} ${S.profile}`;
  if (drafts[key]?.text !== text || drafts[key].of !== of) drafts[key] = {of, text, rows: KINDS[key].parse(text)};
  return drafts[key].rows;
}

function setRows(key, rows) {
  const before = drafts[key].text, text = KINDS[key].format(rows);
  drafts[key] = {...drafts[key], text, rows};
  if (text !== before && text && key === "model.draft_model" && !before) useDrafter();
  if (text !== before) setValue(key, text || null);
  else update();
}

// What keeps the drafter named from being used: another kind of speculative decoding, or null.
function otherSpec() {
  const spec = shown("model.spec"), drafter = shown("model.drafter") || "";
  return spec && spec !== "dflash2" ? spec : /^(mtp|none)/.test(drafter) ? drafter : null;
}

// Naming a drafter asks for DFlash 2.
function useDrafter() {
  if (shown("model.spec") !== "dflash2") setValue("model.spec", "dflash2");
  if (/^(mtp|none)/.test(shown("model.drafter") || "")) setValue("model.drafter", null);
}

async function check(key, name) {
  const at = id(key, name);
  if (!name || checks[at]?.loading) return;
  checks[at] = {loading: true};
  update();
  checks[at] = await api.checkExtra(key, name, S.family, S.folder).catch(e => ({error: e.message}));
  update();
}

function change(key, i, patch) {
  const rows = drafts[key].rows.map((r, n) => (n === i ? {...r, ...patch} : r));
  setRows(key, rows);
  const row = rows[i];
  if (("name" in patch || "which" in patch) && row.name && !nameProblem(row) && !checks[id(key, fullName(row))]) check(key, fullName(row));
}

// The name's field takes everything at once: a name with its file and strength, or an address of Hugging Face.
function rename(key, i, text) {
  const row = drafts[key].rows[i], got = KINDS[key].which === null ? {...nameParts(text, true), which: ""} : nameParts(text, key === "model.ple_table");
  change(key, i, {name: got.name, which: got.which || (got.name === row.name ? row.which : ""), scale: got.scale || row.scale});
}

function add(key, row = {name: "", which: "", scale: ""}) {
  const k = KINDS[key];
  setRows(key, k.many ? [...drafts[key].rows, row] : [row]);
  if (row.name && !checks[id(key, fullName(row))]) check(key, fullName(row));
}

function facts(c) {
  const hit = c.choices?.find(x => x.which === c.which) || c;
  return html`${hit.bytes ? html`<span>${gb(hit.bytes)}${hit.download ? " to download" : ", in this folder"}</span>` : nothing}
    ${c.tested ? html`<span>the one tested with this model</span>` : nothing}${(c.notes || []).map(n => html`<span>${n}</span>`)}
    ${hit.rank ? html`<span>rank ${hit.rank}</span>` : nothing}${hit.base ? html`<span>made for ${hit.base}</span>` : nothing}
    ${c.offline ? html`<span>Hugging Face is not reachable: the downloaded files were checked</span>` : nothing}`;
}

// What the check of an entry found, or how to ask for one.
function status(key, name) {
  const c = checks[id(key, name)], k = KINDS[key];
  if (!c) return html`<button class="btn link" @click=${() => check(key, name)}>Check</button>`;
  if (c.loading) return loading("Checking");
  if (c.error) return html`${pill("bad", "cannot check")}<span>${oneLine(c.error)}</span>`;
  if (c.missing) {
    return html`${pill("warn", "not found")}<span>${c.path} is not on this system. It takes ${k.path}.
      A server in Docker sees its own paths: a file in <code>./hf</code> is <code>/hf/…</code> there.</span>`;
  }
  if (c.ok) return html`${pill("ok", "can be used")}${facts(c)}`;
  if (c.ok === null) return html`${pill("info", "choose one")}<span>the repository has several: choose under ${k.which}</span>`;
  return html`${pill("bad", "cannot be used")}<span>${oneLine(c.why)}</span>`;
}

// The files a check found in the repository: a list to choose from, else a text field.
function which(key, i, row) {
  const k = KINDS[key];
  const set = e => change(key, i, {which: e.target.value.trim().replace(/^:/, "")});
  if (row.name && !isRepo(row.name)) return html`<input type="text" class="wide" disabled .value=${live("")} placeholder="not for a path" aria-label=${k.which}>`;
  const found = [fullName(row), row.name].map(n => checks[id(key, n)]?.choices).find(c => c?.length);
  if (!found) {
    return html`<input type="text" class="wide" aria-label=${k.which} .value=${live(row.which)} placeholder=${k.many ? "only if it has several" : "such as Q8_0"} @change=${set}>`;
  }
  const other = row.which && !found.some(c => c.which === row.which);
  const top = found.some(c => c.which === "");
  return html`<select class="wide" aria-label=${k.which} @change=${set} .value=${live(row.which)}>
    ${top ? nothing : html`<option value="">${found.length > 1 ? "choose one" : `the only one (${found[0].which})`}</option>`}
    ${other ? html`<option value=${row.which}>${row.which}</option>` : nothing}
    ${found.map(c => html`<option value=${c.which} ?disabled=${c.ok === false} title=${c.why || nothing}>${c.which || "at the top"} (${gb(c.bytes)}${c.ok === false ? ", cannot be used" : ""})</option>`)}</select>`;
}

const columns = k => (k.scale ? "" : k.which === null ? "one" : "two");

function entry(key, row, i) {
  const k = KINDS[key], problem = nameProblem(row), name = fullName(row);
  return html`<div class="extra ${columns(k)}">
    <input type="text" class="wide mono" aria-label="Repository or path" .value=${live(row.name)} placeholder=${k.placeholder}
      @change=${e => rename(key, i, e.target.value)}>
    ${k.which === null ? nothing : which(key, i, row)}
    ${k.scale ? html`<input type="number" step="0.1" class="strength" aria-label="Strength" placeholder="1" .value=${live(row.scale)}
      @change=${e => change(key, i, {scale: e.target.value === "" ? "" : String(Number(e.target.value))})}>` : nothing}
    <button class="btn link" @click=${() => setRows(key, drafts[key].rows.filter((_, n) => n !== i))}>Remove</button>
    <div class="meta">${problem ? html`${pill("bad", "not saved")}<span>${problem}</span>` : name ? status(key, name) : html`<span>Type or paste a repository, its address on huggingface.co, or the path of ${k.path}.</span>`}
      ${name && !problem ? versionLine(key, name, n => rename(key, i, n)) : nothing}</div></div>`;
}

async function search(key) {
  const s = searches[key];
  Object.assign(s, {loading: true, error: null});
  update();
  const r = await api.search(model().base_repos[0], s.query || "", KINDS[key].kind).catch(e => ({error: e.message}));
  Object.assign(s, {loading: false, results: r.results, error: r.error});
  update();
}

function finder(key) {
  const k = KINDS[key], s = searches[key];
  if (!s?.open) return nothing;
  const used = new Set(drafts[key].rows.map(r => r.name.split("@")[0]));
  return html`<div class="finder"><div class="row nowrap"><input type="text" class="grow" .value=${live(s.query || "")} aria-label="Search words"
        placeholder="Words in the name (empty: the most downloaded for ${model().name})" @input=${e => { s.query = e.target.value; }}
        @keydown=${e => { if (e.key === "Enter") search(key); }}><button class="btn" ?disabled=${s.loading} @click=${() => search(key)}>Search</button></div>
    ${s.loading ? html`<p>${loading("Searching")}</p>` : s.error ? banner("bad", s.error) : !s.results ? nothing
      : !s.results.length ? html`<p class="small muted">Nothing found.</p>` : html`<div class="grp spaced">${s.results.map(r => html`
        <div class="ck"><div><div class="nm">${r.id}</div><div class="meta">${r.downloads != null ? html`<span>${grouped(r.downloads)} downloads</span>` : nothing}${status(key, r.id)}</div></div>
          <div class="act">${used.has(r.id) ? html`<span class="selected">✓ ${k.many ? "Added" : "Chosen"}</span>`
            : html`<button class="btn" ?disabled=${checks[id(key, r.id)]?.ok === false} @click=${() => add(key, {name: r.id, which: "", scale: ""})}>${k.many ? "Add" : "Use"}</button>`}</div></div>`)}</div>`}</div>`;
}

// The control of model.lora, model.ple_table or model.draft_model (settingGroups' `special`).
export function extras(key, value) {
  const k = KINDS[key], rows = rowsOf(key, value);
  const open = () => {
    searches[key] = {...searches[key], open: !searches[key]?.open};
    update();
    if (searches[key].open && !searches[key].results) search(key);
  };
  return html`<div class="extras">
    ${rows.length ? html`<div class="extra heads ${columns(k)}"><span>Repository or path</span>${k.which === null ? nothing : html`<span>${k.which}</span>`}${k.scale ? html`<span>Strength</span>` : nothing}<span></span></div>` : nothing}
    ${rows.map((r, i) => entry(key, r, i))}
    ${key === "model.draft_model" && rows[0]?.name && otherSpec() ? banner("warn", html`Not used: speculative decoding is set to ${otherSpec()}.
      <button class="btn link" @click=${useDrafter}>Use DFlash 2</button>`) : nothing}
    <div class="row">${k.many || !rows.length ? html`<button class="btn" @click=${() => add(key)}>${k.add}</button>` : nothing}
      <button class="btn link" @click=${open}>${searches[key]?.open ? "Close the search" : "Find on Hugging Face"}</button></div>
    ${finder(key)}
    <div class="small muted">${k.help}</div></div>`;
}

export const EXTRAS = Object.fromEntries(Object.keys(KINDS).map(key => [key, value => extras(key, value)]));
