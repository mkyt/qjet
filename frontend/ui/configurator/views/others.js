// Other checkpoints of a model: in the folder, known to work (models/*.toml), and found on Hugging Face. A checkpoint
// from Hugging Face is checked first (its headers only, a few MB) before it can be chosen; a repository of
// GGUF files or Basalt packs shows each of them, GGUF files checked on request.

import {html, nothing} from "../vendor/lit-html/lit-html.js";
import {live} from "../vendor/lit-html/directives/live.js";
import {S, ui, update} from "../store.js";
import * as api from "../api.js";
import {pill, banner, loading, details, fitPill, fitWhy} from "../components.js";
import {gb, grouped, oneLine} from "../format.js";
import {defaultCheckpoint, unpinned, weightsOf} from "../logic.js";
import {setValue, chooseWeights, weights, version} from "../actions.js";
import {versionLine} from "./versions.js";

const checks = {};  // weights -> /api/check, or {loading}

// (the chosen row: an accent bar and "Selected"; a green row elsewhere means "in this folder")
function row(name, meta, action, chosen, more) {
  return html`<div class="ck ${chosen ? "on" : ""}"><div><div class="nm">${name}</div><div class="meta">${meta}</div>${more || nothing}</div>
    <div class="act">${action}</div></div>`;
}

function choose(w) {
  return w === weights() ? html`<span class="selected">✓ Selected</span>`
    : html`<button class="btn" @click=${() => chooseWeights(w)}>Choose</button>`;
}

// The checkpoint the settings use, always in sight: its name, what is known of it, and whether it changed here.
export function current(m) {
  const w = weights();
  const known = m.checkpoints.find(c => c.weights === w || c.weights === unpinned(w));
  const local = (m.others || []).find(o => o.weights === w);
  const name = known?.label || local?.label || w;
  const changed = !S.st?.first_run && S.settings?.values && S.values["model.weights"] != null
    && S.values["model.weights"] !== S.settings.values["model.weights"];  // (Settings only: the first run saves everything)
  const here = known?.weights === w ? known.present : !!version("model.weights", w)?.current;  // (a pinned version)
  const facts = known ? html`${known.measured ? pill("ok", "measured") : pill("info", "not measured")}
      ${here ? pill("ok", "in this folder") : known.size_gb ? html`<span>${known.size_gb} GB to download</span>` : nothing}
      ${known.quality ? html`<span>${known.quality}</span>` : nothing}`
    : local ? pill("ok", "in this folder") : pill("info", "not in the list known to the engine");
  return html`<div class="current"><div><div class="small muted">Checkpoint</div>
      <div class="nm">${name}${known && known === defaultCheckpoint(m) ? html` <span class="muted">(default)</span>` : nothing}</div>
      <div class="meta">${facts}${changed ? pill("warn", "changed here: Apply to use it") : nothing}</div>
      ${name !== w ? html`<div class="mono small muted">${w}</div>` : nothing}
      ${versionLine("model.weights", w, n => setValue("model.weights", n))}</div>
    <button class="btn" @click=${() => { S.ui.othersOpen = !S.ui.othersOpen; update(); }}>${S.ui.othersOpen ? "Hide others" : "Change"}</button></div>`;
}

async function check(w, allQuants = false) {
  checks[w] = {...(checks[w] || {}), loading: true};
  update();
  checks[w] = await api.check(w, S.folder, allQuants).catch(e => ({error: e.message}));
  update();
}

async function search(m) {
  ui({search: {loading: true}});
  ui({search: await api.search(m.base_repos[0], S.ui.query || "").catch(e => ({error: e.message}))});
}

function pasted() {
  const w = weightsOf(S.ui.query);
  if (!w.includes("/")) return;
  ui({search: {results: [{id: w, kind: "pasted", format: "", downloads: null}]}});
  check(w);
}

// What a check found: whether it runs, the size, the tokenizer and template, and a repository's GGUF quantizations or
// Basalt packs (of several packs none is checked for the repository: one must be chosen).
function compat(w, c) {
  const who = c.quants?.length && c.quant ? `${c.quant}: ` : "";
  const runs = c.ok ? pill("ok", `${who}runs`) : c.error ? pill("bad", `${who}not supported`) : c.choose ? pill("info", "choose one") : pill("info", "not checked by the engine");
  const measured = new Set((S.models?.models || []).flatMap(m => m.checkpoints.filter(k => k.measured).map(k => k.weights)));
  const lines = [
    c.choose && c.quant ? `The smallest quantization was checked (${c.quant}); choose one below.` : null,
    c.error ? oneLine(c.error) : c.choose && !c.quant ? "Several Basalt packs: choose one below." : c.note ? oneLine(c.note) : null,
    c.tokenizer ? `Tokenizer: ${c.tokenizer.text}` : null,
    c.template ? `Chat template: ${c.template.text}` : null,
  ].filter(Boolean);
  const packs = c.format === "basalt";
  const open = S.ui.quantsOpen?.[w] ?? (!c.ok || !!c.choose);  // (the quantization checked does not run: the others, at once)
  const quants = c.quants?.length ? html`<details class="quants" @toggle=${e => { S.ui.quantsOpen = {...S.ui.quantsOpen, [w]: e.target.open}; }}
      ?open=${open}><summary>${c.quants.length} ${packs ? (c.quants.length === 1 ? "Basalt pack" : "Basalt packs") : "quantizations"} in ${c.repo || "this folder"}</summary>
    <table><tr><th>${packs ? "Pack" : "Quantization"}</th><th>Size</th><th>Runs</th><th></th></tr>${c.quants.map(q => {
      const name = q.weights;
      return html`<tr class=${q.file === c.file ? "on" : ""}><td class="mono">${q.tag}${measured.has(name) ? html` ${pill("ok", "measured")}` : nothing}</td><td>${gb(q.bytes)}</td>
        <td>${!q.checked ? html`<span class="muted">not checked</span>` : q.ok ? "yes" : html`no <span class="small muted">${oneLine(q.why)}</span>`}</td>
        <td>${q.checked && q.ok ? choose(name) : nothing}</td></tr>`;
    })}</table>
    ${c.quants.some(q => !q.checked) ? html`<button class="btn link" ?disabled=${c.loading} @click=${() => check(w, true)}>
      ${c.loading ? `Checking every ${packs ? "pack" : "quantization"}` : `Check every ${packs ? "pack" : "quantization"}`}</button>
      <span class="small muted">reads each one's header (a few MB each; about 6 s each on a 15 MB/s line)</span>` : nothing}</details>` : nothing;
  return html`<div class="compat"><div class="meta">${runs}${c.bytes ? html`<span>${gb(c.bytes)}${c.download ? `, ${gb(c.download)} to download` : ", in this folder"}</span>` : nothing}</div>
    ${lines.map(l => html`<div class="small">${l}</div>`)}${quants}</div>`;
}

function state(w) {
  const c = checks[w];
  if (!c) return html`<button class="btn link" @click=${() => check(w)}>Check</button>`;
  if (c.loading && !c.quants) return loading("checking");
  return nothing;
}

function found(r) {
  const c = checks[r.id];
  const ok = c && !c.error && !(c.choose && !c.quant) && (c.ok || c.ok == null) && (!c.loading || c.quants);
  const w = c?.choice || r.id;
  return row(r.id, html`${pill("", r.kind)}${r.format ? html`<span>${r.format}</span>` : nothing}
    ${r.downloads != null ? html`<span>${grouped(r.downloads)} downloads</span>` : nothing}${state(r.id)}`,
    ok ? choose(w) : nothing, w === weights(), c && (!c.loading || c.quants) ? compat(r.id, c) : nothing);
}

function local(o) {
  const c = checks[o.weights];
  return row(o.label, html`${pill("ok", "in this folder")}<span>found by its config or file header</span>${state(o.weights)}`,
    choose(o.weights), o.weights === weights(), c && (!c.loading || c.quants) ? compat(o.weights, c) : nothing);
}

export function others(m) {
  const def = defaultCheckpoint(m);
  const inFolder = m.others || [];
  const s = S.ui.search;
  const body = html`
    ${inFolder.length ? html`<h4 class="first">In this folder</h4><div class="grp">${inFolder.map(local)}</div>` : nothing}
    <h4 class=${inFolder.length ? "" : "first"}>Known to the engine</h4><div class="grp">${m.checkpoints.map(c =>
      row(html`${c.label}${c === def ? html` <span class="muted">(default)</span>` : nothing}`,
          html`${c.measured ? pill("ok", "measured") : pill("info", "not measured")}${c.size_gb ? html`<span>${c.size_gb} GB</span>` : nothing}${c.vram_gib ? html`<span>${c.vram_gib} GiB of VRAM for the weights</span>` : nothing}${c.quality ? html`<span>${c.quality}</span>` : nothing}${c.present ? pill("ok", "in this folder") : nothing}${fitPill(c.fit)}`,
          choose(c.weights), c.weights === weights(), fitWhy(c.fit)))}</div>
    <h4>Hugging Face</h4>
    <div class="row nowrap"><input type="text" class="grow" .value=${live(S.ui.query || "")} @input=${e => { S.ui.query = e.target.value; }}
        @keydown=${e => { if (e.key === "Enter") search(m); }} placeholder="Search derivatives of ${m.base_repos[0]}, or paste a repository">
      <button class="btn" @click=${() => search(m)}>Search</button><button class="btn" @click=${pasted}>Check this one</button></div>
    ${s?.loading ? html`<p>${loading("Searching")}</p>` : s?.error ? banner("bad", s.error)
      : s?.results ? (s.results.length ? html`<div class="grp spaced">${s.results.map(found)}</div>` : html`<p class="small muted">Nothing found.</p>`) : nothing}
    <p class="small muted tight">Hugging Face is searched only when you press Search. Check reads a checkpoint's headers (a few MB), nothing else: whether it runs, its tokenizer and chat template next to the model's, and a repository's GGUF quantizations or Basalt packs.</p>`;
  return details(S.ui.othersOpen, open => { S.ui.othersOpen = open; }, "Other checkpoints", "optional: other quantizations, fine-tunes", body);
}
