// Models: the checkpoints of every model, which are in the folder, downloads (they go on while the server runs).

import {html, nothing} from "../vendor/lit-html/lit-html.js";
import {S} from "../store.js";
import * as api from "../api.js";
import {pill, loading, progress} from "../components.js";
import {startDownload, pollDownloads} from "../actions.js";

function jobRow(j) {
  return html`<div class="ck"><div><div class="nm">${j.label}</div>${progress(j)}
      <div class="meta"><span>${j.state}</span><span>${j.message}</span></div></div>
    <div class="act">${j.state === "running" ? html`<button class="btn" @click=${() => api.stopDownload(j.id).then(pollDownloads)}>Pause</button>` : nothing}</div></div>`;
}

function checkpointRow(m, c) {
  return html`<div class="ck ${c.present ? "have" : ""}"><div><div class="nm">${c.label}</div><div class="meta">
      ${pill("ok", "measured")}${c.size_gb ? html`<span>${c.size_gb} GB</span>` : nothing}${c.quality ? html`<span>${c.quality}</span>` : nothing}
      ${c.decode ? html`<span>${c.decode}</span>` : nothing}<span class="mono">${c.weights}</span></div></div>
    <div class="act">${c.present ? pill("ok", "in this folder")
      : html`<button class="btn" @click=${() => startDownload(c.label, m.default_profile, {"model.weights": c.weights})}>Download</button>`}</div></div>`;
}

export function modelsView() {
  if (!S.models) return html`<p>${loading("Reading the models")}</p>`;
  const recent = S.jobs.filter(j => j.state === "running" || Date.now() / 1000 - j.started < 3600);
  return html`<div class="panel"><div class="body">
    <p class="small">Models folder: <b class="mono">${S.folder || "?"}</b></p>
    ${recent.length ? html`<h4 class="first">Downloads</h4><div class="grp">${recent.map(jobRow)}</div>` : nothing}
    ${S.models.models.map(m => html`<div class="grp"><div class="hd">${m.name} <span class="muted small">${(m.summary || []).join(" · ")}</span></div>
      ${m.checkpoints.map(c => checkpointRow(m, c))}
      ${(m.others || []).map(o => html`<div class="ck have"><div><div class="nm">${o.label}</div><div class="meta">${pill("info", "found in this folder")}</div></div>
        <div class="act">${pill("ok", "in this folder")}</div></div>`)}</div>`)}
    <p class="small muted">A download includes what the model's shipped preset needs (its draft model, the vision tower).
      To use a model, choose its preset in Settings. Other checkpoints: Get started → Model → Other checkpoints.</p>
  </div></div>`;
}
