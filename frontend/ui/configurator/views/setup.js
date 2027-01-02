// The first run: where to keep the models -> which model (and its settings) -> download -> ready (address, port,
// API key) -> Start. Nothing is written until Start; nothing is downloaded until step 3.

import {html, nothing} from "../vendor/lit-html/lit-html.js";
import {live} from "../vendor/lit-html/directives/live.js";
import {S, ui, update} from "../store.js";
import * as api from "../api.js";
import {pill, banner, loading, option, details, hardware, needs, estimate, fitPill, fitWhy, progress, settingGroups} from "../components.js";
import {gb} from "../format.js";
import {defaultCheckpoint, startCheckpoint, sizeRange, requiresMet, missing} from "../logic.js";
import {model, pending, newPreset, loadPreset, chooseFamily, loadModels, setValue, weights, startDownload, job} from "../actions.js";
import {wantBlock} from "./want.js";
import {others, current} from "./others.js";
import {EXTRAS} from "./extras.js";
import {presetName} from "./name.js";
import {ready, enterReady} from "./ready.js";

const STEPS = ["Where to keep models", "Model", "Download", "Ready"];

export async function startSetup() {
  ui({step: 1, host: "127.0.0.1", port: 8000, key: null, modelSwitch: null});
  api.models("").then(models => { S.models = S.models || models; update(); }).catch(() => {});  // (the sizes)
  const r = await api.folders();
  S.folders = r.folders.sort((a, b) => b.models.length - a.models.length);
  update({folder: S.folders[0]?.path});
}

// ------------------------------------------------------------ 1. the folder

function folderOption(f) {
  const n = f.models.length;
  return option(f.path === S.folder, () => update({folder: f.path}), html`
    <b class="mono">${f.path}</b>
    ${n ? pill("ok", `has ${n} model${n > 1 ? "s" : ""}`) : pill("", f.exists ? "no models" : "new")}
    <span class="muted small">${f.free != null ? `${gb(f.free)} free` : ""}</span>
    ${n ? html`<div class="row tags">${f.models.map(m => pill("", m.label))}</div>` : nothing}
    ${f.links.length ? html`<div class="small">${pill("warn", "WSL links")} ${f.links.join(", ")}: Windows cannot read them. Run
      <code>python\\python.exe app\\scripts\\download_weights.py --fix-links</code> with HF_HOME set to this folder.</div>` : nothing}`);
}

// The folder typed, or chosen in the system's dialog.
async function addFolder(path = S.ui.otherFolder) {
  path = (path || "").trim();
  if (!path) return;
  const f = (await api.folders(path)).folders[0];
  S.ui.otherFolder = "";
  update({folders: [f, ...S.folders.filter(x => x.path !== f.path)], folder: f.path});
}

async function browse() {
  ui({picking: true, error: null});
  try {
    await addFolder(await api.pickFolder(S.ui.otherFolder?.trim() || S.folder));
    ui({picking: false});
  } catch (e) {
    ui({picking: false, error: e.message});
  }
}

const sizes = () => sizeRange(S.models?.models)?.join("–");

function stepFolder() {
  if (!S.folders) return html`${hardware(S.st?.hardware, S.rate)}<p>${loading("Looking for folders with models")}</p>`;
  return html`${hardware(S.st?.hardware, S.rate)}
    <h3>Where do you want to keep the models?</h3>
    <p class="muted small">Models are large (${sizes() || "tens of"} GB each). Folders that already have some come first.</p>
    ${S.folders.map(folderOption)}
    <div class="row"><input type="text" class="grow" placeholder="Another folder (it is made if missing)"
      .value=${live(S.ui.otherFolder || "")} @input=${e => { S.ui.otherFolder = e.target.value; }}>
      <button class="btn" @click=${() => addFolder()}>Use this folder</button>
      ${S.st?.pick_folder ? html`<button class="btn" ?disabled=${S.ui.picking} @click=${browse}>Browse…</button>` : nothing}</div>`;
}

// ------------------------------------------------------------ 2. the model

function card(m) {
  const c = startCheckpoint(m);
  return html`<div class="card ${m.family === S.family ? "sel" : ""} ${c.present ? "have" : ""}" @click=${() => chooseFamily(m.family)}>
    <b class="t">${m.name}</b><span class="muted">${c.label}</span>
    <ul>${(m.summary || []).map(s => html`<li>${s}</li>`)}</ul>
    ${c.decode ? html`<div class="size">${c.decode}</div>` : nothing}
    <div class="size">${c.size_gb ? `weights ${c.size_gb} GB ` : ""}${c.present ? pill("ok", "in this folder") : nothing}</div>
    ${c.fit ? html`<div class="meta fit">${fitPill(c.decode ? {...c.fit, tok_s: null} : c.fit)}</div>` : nothing}</div>`;
}

// Why another checkpoint than the model's default was chosen here, or that none runs.
function smaller(m) {
  const c = defaultCheckpoint(m), now = m.checkpoints.find(k => k.weights === weights());
  if (now?.fit?.ok === false) return banner("bad", html`<b>${now.label} does not fit here.</b>${fitWhy(now.fit, true)}`);
  if (now === c || c.fit?.ok !== false) return nothing;
  return banner("", html`<b>${c.label}</b> needs more memory than there is here, so ${now?.label || "a smaller checkpoint"} is chosen.${fitWhy(c.fit, true)}`);
}

function modelSettings() {
  if (!S.settings) return loading("Reading");
  const values = {...S.settings.values, ...S.values};
  const rows = S.settings.rows.filter(r => !r.global && r.level === "advanced" && !["sampling", "server"].includes(r.group) && requiresMet(r, values));
  return settingGroups(rows, values, key => (key in S.values ? "changed here" : ""), setValue, EXTRAS);
}

function stepModel() {
  if (!S.models) return html`<p>${loading("Reading the models")}</p>`;
  const m = model();
  return html`<h3>Which model do you want to use?</h3>
    <p class="muted small">You can add others later from <b>Models</b>, without stopping this one. Speeds: one request on an RTX 5090 at 400 W.</p>
    <div class="cards">${S.models.models.map(card)}</div>
    ${m ? html`
      <div class="row chosen"><b>${m.name}</b> ${needs(S.files, S.rate)}</div>${current(m)}${smaller(m)}
      ${details(S.ui.customOpen, open => { S.ui.customOpen = open; }, "Customize", "context, requests, images, and this model's settings", html`
        ${wantBlock(m)}${estimate(S.plan)}
        ${details(S.ui.modelSettingsOpen, open => { S.ui.modelSettingsOpen = open; }, `${m.name} settings`, null, modelSettings())}`)}
      ${others(m)}${presetName()}` : nothing}`;
}

// ------------------------------------------------------------ 3. the download

function stepDownload() {
  const j = job(S.ui.job);
  if (!j) return html`<p>${loading("Starting the download")}</p>`;
  return html`<h3>${missing(S.files) === "link" ? "Linking the files of" : "Downloading"} ${model().name}</h3>
    ${j.total || missing(S.files) !== "link" ? progress(j) : nothing}
    <p class="small muted">${j.message}</p>
    ${j.state === "failed" ? banner("bad", html`The download stopped: ${j.message}. Resume continues where it stopped.`) : nothing}
    ${j.state === "stopped" ? banner("warn", "Paused. Resume continues where it stopped.") : nothing}
    <p class="small muted">Every file is checked (SHA-256). You can close this window: the download goes on, and opening the window again shows it.</p>`;
}

async function download() {
  ui({step: 3, job: null});
  const id = await startDownload(model().name, S.profile, S.values);
  ui({job: id});
  watch(id);
}

function watch(id) {
  const j = job(id);
  if (j && j.state === "done" && S.ui.step === 3) return enterReady();
  if (!j || j.state === "running") setTimeout(() => watch(id), 1000);
}

// ------------------------------------------------------------ the footer

async function next() {
  const step = S.ui.step;
  if (step === 1) {
    ui({step: 2});
    update({models: null, family: null, profile: null, settings: null, values: {}, files: null, plan: null, want: null});
    return loadModels();  // (no model is chosen for the user)
  }
  if (step === 2) return missing(S.files) ? download() : enterReady();
  if (step === 3) return enterReady();
}

async function start() {
  const request = {
    profile: S.profile, values: pending(), save_as: newPreset().needed ? S.ui.saveAs : undefined,
    server: {host: S.ui.host, port: S.ui.port, hf_home: S.folder, api_key: S.ui.key,
             model_switch: S.ui.modelSwitch ?? undefined},  // (untouched: as it is)
  };
  try {
    const {profile} = await api.save(request);
    S.st = await api.state();
    await loadPreset(profile);  // (what is saved, for Settings: no changes are left)
    ui({saved: true, error: null});
  } catch (e) {
    ui({error: e.message});
  }
}

function footer(show) {
  const step = S.ui.step;
  const f = S.files;
  const j = job(S.ui.job);
  const busy = !f || f.loading;
  const back = html`<button class="btn" @click=${() => ui({step: step === 4 ? 2 : step - 1})}>Back</button>`;
  let note = "", buttons = nothing;
  if (step === 1) {
    note = "Nothing is downloaded until step 3.";
    buttons = html`<button class="btn pri" ?disabled=${!S.folder} @click=${next}>Next</button>`;
  } else if (step === 2) {
    const unnamed = newPreset().problem !== null;
    note = !S.family ? "Choose a model." : unnamed ? "Name your preset to go on." : busy || f.error ? "" : f.bytes ? `${gb(f.bytes)} to download.` : missing(f) ? "Files to link: nothing to download." : "Everything is in this folder: nothing to download.";
    buttons = html`${back}<button class="btn pri" ?disabled=${busy || !!f?.error || unnamed} @click=${next}>${busy ? "Next" : {download: "Download", link: "Link"}[missing(f)] || "Next"}</button>`;
  } else if (step === 3) {
    buttons = !j ? nothing : j.state === "running" ? html`<button class="btn" @click=${() => api.stopDownload(j.id)}>Pause</button>`
      : j.state === "done" ? html`<button class="btn pri" @click=${next}>Next</button>`
      : html`${back}<button class="btn pri" @click=${download}>Resume</button>`;
  } else {
    buttons = S.ui.saved ? html`<button class="btn" @click=${() => show("settings")}>Settings</button>`
      : html`${back}<button class="btn pri" ?disabled=${S.ui.portState === "in use"} @click=${start}>Start</button>`;
  }
  return html`<div class="foot"><span class="note">${note}</span>${buttons}</div>`;
}

export function setupView(show) {
  const step = S.ui.step || 1;
  const body = [stepFolder, stepModel, stepDownload, ready][step - 1]();
  return html`<div class="panel"><div class="body">
      <div class="steps">${STEPS.map((s, i) => html`<span class=${i + 1 === step ? "on" : i + 1 < step ? "done" : ""}>${i + 1 < step ? "✓ " : ""}${i + 1} ${s}</span>`)}</div>
      ${body}
      ${S.ui.error ? banner("bad", S.ui.error) : nothing}
    </div>${footer(show)}</div>`;
}
