// Other checkpoints of a model: in the folder, known to work (models/*.toml), and found on Hugging Face. A checkpoint
// from Hugging Face is checked first (its headers only, a few MB) before it can be chosen; a GGUF repository shows
// its quantizations, each checked on request.

import {html, nothing} from "../vendor/lit-html/lit-html.js";
import {live} from "../vendor/lit-html/directives/live.js";
import {S, ui, update} from "../store.js";
import * as api from "../api.js";
import {pill, banner, loading, details} from "../components.js";
import {gb, grouped, oneLine} from "../format.js";
import {defaultCheckpoint, repoOf} from "../logic.js";
import {setValue, weights} from "../actions.js";

const checks = {};  // weights -> /api/check, or {loading}

function row(name, meta, action, chosen, more) {
  return html`<div class="ck ${chosen ? "have" : ""}"><div><div class="nm">${name}</div><div class="meta">${meta}</div>${more || nothing}</div>
    <div class="act">${action}</div></div>`;
}

function choose(w) {
  const chosen = w === weights();
  return html`<button class="btn" ?disabled=${chosen} @click=${() => setValue("model.weights", w)}>${chosen ? "Chosen" : "Choose"}</button>`;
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
  const w = String(S.ui.query || "").includes(":") ? String(S.ui.query).trim() : repoOf(S.ui.query);
  if (!w.includes("/")) return;
  ui({search: {results: [{id: w, kind: "pasted", format: "", downloads: null}]}});
  check(w);
}

// What a check found: whether it runs, the size, the tokenizer and template, and a GGUF repository's quantizations.
function compat(w, c) {
  const who = c.quants?.length && c.quant ? `${c.quant}: ` : "";
  const runs = c.ok ? pill("ok", `${who}runs`) : c.error ? pill("bad", `${who}not supported`) : pill("info", "not checked by the engine");
  const measured = new Set((S.models?.models || []).flatMap(m => m.checkpoints.filter(k => k.measured).map(k => k.weights)));
  const lines = [
    c.error ? oneLine(c.error) : c.note ? oneLine(c.note) : null,
    c.tokenizer ? `Tokenizer: ${c.tokenizer.text}` : null,
    c.template ? `Chat template: ${c.template.text}` : null,
  ].filter(Boolean);
  const open = S.ui.quantsOpen?.[w] ?? !c.ok;  // (the quantization checked does not run: the others, at once)
  const quants = c.quants?.length ? html`<details class="quants" @toggle=${e => { S.ui.quantsOpen = {...S.ui.quantsOpen, [w]: e.target.open}; }}
      ?open=${open}><summary>${c.quants.length} quantizations in ${c.repo || "this folder"}</summary>
    <table><tr><th>Quantization</th><th>Size</th><th>Runs</th><th></th></tr>${c.quants.map(q => {
      const name = `${c.repo}:${q.tag}`;
      return html`<tr class=${q.file === c.file ? "on" : ""}><td class="mono">${q.tag}${measured.has(name) ? html` ${pill("ok", "measured")}` : nothing}</td><td>${gb(q.bytes)}</td>
        <td>${!q.checked ? html`<span class="muted">not checked</span>` : q.ok ? "yes" : html`no <span class="small muted">${oneLine(q.why)}</span>`}</td>
        <td>${q.checked && q.ok ? choose(name) : nothing}</td></tr>`;
    })}</table>
    ${c.quants.some(q => !q.checked) ? html`<button class="btn link" ?disabled=${c.loading} @click=${() => check(w, true)}>
      ${c.loading ? "Checking every quantization" : "Check every quantization"}</button>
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
  const ok = c && !c.error && (c.ok || c.ok == null) && (!c.loading || c.quants);
  const w = c?.quant && !r.id.includes(":") ? `${c.repo}:${c.quant}` : r.id;
  return row(r.id, html`${pill("", r.kind)}${r.format ? html`<span>${r.format}</span>` : nothing}
    ${r.downloads != null ? html`<span>${grouped(r.downloads)} downloads</span>` : nothing}${state(r.id)}`,
    ok ? choose(w) : nothing, w === weights(), c && (!c.loading || c.quants) ? compat(r.id, c) : nothing);
}

function local(o) {
  const c = checks[o.weights];
  return row(o.label, html`${pill("ok", "in this folder")}<span>found by its config or GGUF header</span>${state(o.weights)}`,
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
          html`${c.measured ? pill("ok", "measured") : pill("info", "not measured")}${c.size_gb ? html`<span>${c.size_gb} GB</span>` : nothing}${c.vram_gib ? html`<span>${c.vram_gib} GiB of VRAM for the weights</span>` : nothing}${c.quality ? html`<span>${c.quality}</span>` : nothing}${c.present ? pill("ok", "in this folder") : nothing}`,
          choose(c.weights), c.weights === weights()))}</div>
    <h4>Hugging Face</h4>
    <div class="row nowrap"><input type="text" class="grow" .value=${live(S.ui.query || "")} @input=${e => { S.ui.query = e.target.value; }}
        @keydown=${e => { if (e.key === "Enter") search(m); }} placeholder="Search derivatives of ${m.base_repos[0]}, or paste a repository">
      <button class="btn" @click=${() => search(m)}>Search</button><button class="btn" @click=${pasted}>Check this one</button></div>
    ${s?.loading ? html`<p>${loading("Searching")}</p>` : s?.error ? banner("bad", s.error)
      : s?.results ? (s.results.length ? html`<div class="grp spaced">${s.results.map(found)}</div>` : html`<p class="small muted">Nothing found.</p>`) : nothing}
    <p class="small muted tight">Hugging Face is searched only when you press Search. Check reads a checkpoint's headers (a few MB), nothing else: whether it runs, its tokenizer and chat template next to the model's, and a GGUF repository's quantizations.</p>`;
  return details(S.ui.othersOpen, open => { S.ui.othersOpen = open; }, "Other checkpoints", "optional: other quantizations, fine-tunes", body);
}
