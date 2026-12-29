// Models: the checkpoints of every model, which are in the folder, downloads (they go on while the server runs).

import {html, nothing} from "../vendor/lit-html/lit-html.js";
import {S, ui} from "../store.js";
import * as api from "../api.js";
import {pill, loading, progress, banner, fitPill, fitWhy} from "../components.js";
import {startDownload, pollDownloads, askRemove, confirmRemove, useCheckpoint, inUse} from "../actions.js";
import {gb} from "../format.js";
import {presetFor} from "../logic.js";

// The row's Remove, or while it is asked: what it deletes and the presets that use it, to confirm.
function removeControls(weights) {
  if (weights === inUse()) return pill("info", "in use");
  const r = S.ui.removing;
  if (!r || r.weights !== weights) return html`<button class="btn" @click=${() => askRemove(weights)}>Remove</button>`;
  return html`<button class="btn" @click=${() => ui({removing: null})}>Keep</button>`;
}

function removePanel(weights) {
  const r = S.ui.removing;
  if (!r || r.weights !== weights) return nothing;
  if (r.loading) return html`<div class="small">${loading(r.deleting ? "Deleting" : "Looking at its files")}</div>`;
  if (r.error) return banner("bad", html`${r.error}`);
  const what = r.whole ? html`the folder of <span class="mono">${r.repo}</span>` : html`the files of this quantization in <span class="mono">${r.repo}</span>`;
  return banner("warn", html`Deletes ${what} (${gb(r.bytes)}). Its draft model and other checkpoints stay.
    ${r.presets?.length ? html`<br>Used by the preset${r.presets.length > 1 ? "s" : ""} <b>${r.presets.join(", ")}</b>, which would download it again.` : nothing}
    ${r.note ? html`<br>${r.note}.` : nothing}
    <div class="row"><button class="btn danger" @click=${confirmRemove}>Delete ${gb(r.bytes)}</button></div>`);
}

function jobRow(j) {
  return html`<div class="ck"><div><div class="nm">${j.label}</div>${progress(j)}
      <div class="meta"><span>${j.state}</span><span>${j.message}</span></div></div>
    <div class="act">${j.state === "running" ? html`<button class="btn" @click=${() => api.stopDownload(j.id).then(pollDownloads)}>Pause</button>` : nothing}</div></div>`;
}

let show_ = () => {};
const use = (m, weights) => weights === inUse() ? nothing
  : html`<button class="btn" @click=${() => useCheckpoint(m.family, weights, show_)}>Use</button>`;

function checkpointRow(m, c) {
  return html`<div class="ck ${c.present ? "have" : ""}"><div><div class="nm">${c.label}</div><div class="meta">
      ${c.measured ? pill("ok", "measured") : pill("info", "not measured")}${c.size_gb ? html`<span>${c.size_gb} GB</span>` : nothing}${c.quality ? html`<span>${c.quality}</span>` : nothing}
      ${c.decode ? html`<span>${c.decode}</span>` : nothing}${fitPill(c.fit && c.decode ? {...c.fit, tok_s: null} : c.fit)}<span class="mono">${c.weights}</span></div>
    ${fitWhy(c.fit)}
    ${removePanel(c.weights)}</div>
    <div class="act">${c.present ? html`${pill("ok", "in this folder")} ${use(m, c.weights)} ${removeControls(c.weights)}`
      : html`<button class="btn" @click=${() => startDownload(c.label, presetFor(m, c.weights), {"model.weights": c.weights})}>Download</button>`}</div></div>`;
}

export function modelsView(show) {
  show_ = show;
  if (!S.models) return html`<p>${loading("Reading the models")}</p>`;
  const recent = S.jobs.filter(j => j.state === "running" || Date.now() / 1000 - j.started < 3600);
  return html`<div class="panel"><div class="body">
    <p class="small">Models folder: <b class="mono">${S.folder || "?"}</b></p>
    ${S.ui.removed ? banner("ok", html`Deleted <span class="mono">${S.ui.removed.weights}</span> (${gb(S.ui.removed.bytes)}).`) : nothing}
    ${recent.length ? html`<h4 class="first">Downloads</h4><div class="grp">${recent.map(jobRow)}</div>` : nothing}
    ${S.models.models.map(m => html`<div class="grp"><div class="hd">${m.name} <span class="muted small">${(m.summary || []).join(" · ")}</span></div>
      ${m.checkpoints.filter(c => c.measured || c.present).map(c => checkpointRow(m, c))}
      ${(m.others || []).map(o => html`<div class="ck have"><div><div class="nm">${o.label}</div><div class="meta">${pill("info", "found in this folder")}</div>
        ${removePanel(o.weights)}</div>
        <div class="act">${pill("ok", "in this folder")} ${use(m, o.weights)} ${removeControls(o.weights)}</div></div>`)}</div>`)}
    <p class="small muted">A download includes what the model's shipped preset needs (its draft model, the vision tower).
      Use opens Settings with the model's preset and that checkpoint; Apply saves it as a preset of yours. Other
      checkpoints (Hugging Face): Settings → Other checkpoints.</p>
  </div></div>`;
}
