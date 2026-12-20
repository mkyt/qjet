// Other checkpoints of a model: in the folder, known to work (models/*.toml), and found on Hugging Face. A checkpoint
// from Hugging Face is checked first (its headers only, a few MB) before it can be chosen.

import {html, nothing} from "../vendor/lit-html/lit-html.js";
import {live} from "../vendor/lit-html/directives/live.js";
import {S, ui, update} from "../store.js";
import * as api from "../api.js";
import {pill, banner, loading, details} from "../components.js";
import {gb, grouped, oneLine} from "../format.js";
import {defaultCheckpoint, repoOf} from "../logic.js";
import {setValue, weights} from "../actions.js";

const checks = {};  // repository -> /api/check, or {loading}

function row(name, meta, action, chosen) {
  return html`<div class="ck ${chosen ? "have" : ""}"><div><div class="nm">${name}</div><div class="meta">${meta}</div></div>
    <div class="act">${action}</div></div>`;
}

function choose(w) {
  const chosen = w === weights();
  return html`<button class="btn" ?disabled=${chosen} @click=${() => setValue("model.weights", w)}>${chosen ? "Chosen" : "Choose"}</button>`;
}

async function check(repo) {
  checks[repo] = {loading: true};
  update();
  checks[repo] = await api.check(repo, S.folder).catch(e => ({error: e.message}));
  update();
}

async function search(m) {
  ui({search: {loading: true}});
  ui({search: await api.search(m.base_repos[0], S.ui.query || "").catch(e => ({error: e.message}))});
}

function pasted() {
  const repo = repoOf(S.ui.query);
  if (!repo.includes("/")) return;
  ui({search: {results: [{id: repo, kind: "pasted", format: "", downloads: null}]}});
  check(repo);
}

function found(r) {
  const c = checks[r.id];
  const state = !c ? html`<button class="btn link" @click=${() => check(r.id)}>Check</button>`
    : c.loading ? loading("checking")
    : c.error ? html`${pill("bad", "not supported")} <span class="small">${oneLine(c.error)}</span>`
    : html`${pill("info", "checked")} ${c.bytes ? `${gb(c.bytes)} to download` : "in this folder"}`;
  const ok = c && !c.loading && !c.error;
  return row(r.id, html`${pill("", r.kind)}${r.format ? html`<span>${r.format}</span>` : nothing}
    ${r.downloads != null ? html`<span>${grouped(r.downloads)} downloads</span>` : nothing}${state}`, ok ? choose(r.id) : nothing, r.id === weights());
}

export function others(m) {
  const def = defaultCheckpoint(m);
  const inFolder = m.others || [];
  const s = S.ui.search;
  const body = html`
    ${inFolder.length ? html`<h4 class="first">In this folder</h4><div class="grp">${inFolder.map(o =>
      row(o.label, html`${pill("ok", "in this folder")}<span>found by its config or GGUF header</span>`, choose(o.weights), o.weights === weights()))}</div>` : nothing}
    <h4 class=${inFolder.length ? "" : "first"}>Known to work</h4><div class="grp">${m.checkpoints.map(c =>
      row(html`${c.label}${c === def ? html` <span class="muted">(default)</span>` : nothing}`,
          html`${pill("ok", "measured")}${c.quality ? html`<span>${c.quality}</span>` : nothing}${c.present ? pill("ok", "in this folder") : nothing}`,
          choose(c.weights), c.weights === weights()))}</div>
    <h4>Hugging Face</h4>
    <div class="row nowrap"><input type="text" class="grow" .value=${live(S.ui.query || "")} @input=${e => { S.ui.query = e.target.value; }}
        @keydown=${e => { if (e.key === "Enter") search(m); }} placeholder="Search derivatives of ${m.base_repos[0]}, or paste a repository">
      <button class="btn" @click=${() => search(m)}>Search</button><button class="btn" @click=${pasted}>Check this one</button></div>
    ${s?.loading ? html`<p>${loading("Searching")}</p>` : s?.error ? banner("bad", s.error)
      : s?.results ? (s.results.length ? html`<div class="grp spaced">${s.results.map(found)}</div>` : html`<p class="small muted">Nothing found.</p>`) : nothing}
    <p class="small muted tight">Hugging Face is searched only when you press Search. Check reads a checkpoint's headers (a few MB), nothing else.</p>`;
  return details(S.ui.othersOpen, open => { S.ui.othersOpen = open; }, "Other checkpoints", "optional: other quantizations, fine-tunes", body);
}
