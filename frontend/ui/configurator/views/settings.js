// Settings: the preset in use (or another), "what you want", the model's own settings, the server's, and every
// setting with where its value comes from. Apply writes the files (downloading first what the settings need); the
// server applies them when the running requests finish.

import {html, nothing} from "../vendor/lit-html/lit-html.js";
import {live} from "../vendor/lit-html/directives/live.js";
import {S, ui, update} from "../store.js";
import * as api from "../api.js";
import {banner, loading, details, field, control, needs, estimate, settingGroups} from "../components.js";
import {gb, duration} from "../format.js";
import {requiresMet, effect, changed} from "../logic.js";
import {model, weights, pending, loadPreset, setValue, startDownload, finished, job} from "../actions.js";
import {wantBlock} from "./want.js";
import {others} from "./others.js";

const SOURCES = {default: "default", environment: "fixed by an environment variable"};
function source(key) {
  if (key in S.values || key in S.serverChanges) return "changed here";
  const s = S.settings?.sources?.[key];
  return SOURCES[s || "default"] || s;
}

function presets() {
  const byFamily = new Map();
  for (const p of S.models.profiles) {
    const f = p.family || "?";
    if (!byFamily.has(f)) byFamily.set(f, []);
    byFamily.get(f).push(p);
  }
  return html`<select .value=${live(S.profile)} @change=${e => loadPreset(e.target.value)}>${[...byFamily].map(([f, ps]) => html`
    <optgroup label=${model(f)?.name || f}>${ps.map(p => html`<option value=${p.name}>${p.name}${p.source === "shipped" ? " (shipped)" : ""}${p.error ? " — error" : ""}</option>`)}</optgroup>`)}
  </select>`;
}

function setServer(key, value) {
  S.serverChanges = {...S.serverChanges, [key]: value};
  update();
}

// The API key is never shown once saved: set or not, and a new one shown once.
function apiKey() {
  const v = S.serverChanges["server.api_key"];
  const set = v !== undefined ? v !== null : S.settings.values["server.api_key"] === "set";
  const fresh = async () => setServer("server.api_key", await api.newKey());
  return html`<label class="small"><input type="checkbox" .checked=${live(set)}
      @change=${async e => (e.target.checked ? fresh() : setServer("server.api_key", null))}> Require an API key</label>
    ${typeof v === "string" ? html` <input type="text" class="mono key" readonly .value=${v}> <span class="why">copy it now: it is not shown again</span>`
      : set ? html`<span class="why">set (not shown)</span> <button class="btn link" @click=${fresh}>New key</button>` : nothing}`;
}

function serverSettings() {
  const rows = S.settings.rows.filter(r => r.global && r.level !== "dev" && r.key !== "profile");
  const values = {...S.settings.values, ...S.serverChanges};
  return html`<div class="set">${rows.map(r => field(r.label,
    r.key === "server.api_key" ? apiKey() : control(r, values[r.key], v => setServer(r.key, v)), source(r.key)))}</div>`;
}

function allSettings() {
  const values = {...S.settings.values, ...S.values, ...S.serverChanges};
  const when = {now: "at once", engine: "engine reload", server: "server restart"};
  return html`<table><tr><th>Key</th><th>Value</th><th>From</th><th>Applies</th></tr>${S.settings.rows.map(r => html`
    <tr><td class="mono">${r.key}</td><td class="mono">${JSON.stringify(values[r.key] ?? null)}</td><td>${source(r.key)}</td><td>${when[r.apply]}</td></tr>`)}</table>`;
}

const newPreset = () => S.profile !== S.models.chosen;
const keys = () => [...Object.keys(pending()), ...Object.keys(changed(S.serverChanges, S.settings.values))];

function applyNote() {
  if (S.ui.applied) return banner(S.ui.appliedKind || "ok", S.ui.applied);
  if (!keys().length && !newPreset()) return nothing;
  const what = {now: html`<b>Applies at once.</b>`,
                engine: html`<b>Apply reloads the engine</b> when the running requests finish (the prefix cache is emptied).`,
                server: html`<b>Apply restarts the server</b> when the running requests finish.`}[effect(keys(), S.settings.rows, newPreset() ? "engine" : "now")];
  return banner("warn", html`${what}${S.files?.bytes ? html` It needs a download first (<b>${gb(S.files.bytes)}</b>); the server keeps the current settings meanwhile.` : nothing}`);
}

async function apply() {
  const request = {profile: S.profile, values: pending(), server: changed(S.serverChanges, S.settings.values),
                   base: S.settings.hash, save_as: S.settings.shipped ? S.ui.saveAs || S.settings.own_name : undefined};
  try {
    if (S.files?.bytes) {
      const id = await startDownload(S.profile, S.profile, S.values);
      ui({applying: id, applied: null});
      await finished(id);
    }
    const out = await api.save(request);
    const when = {now: "It applies at once.", engine: "The engine reloads with them when the running requests finish.",
                  server: "The server restarts with them when the running requests finish."}[out.effect];
    ui({applying: null, applied: `Saved (${out.written.join(", ") || "nothing changed"}). ${when}`, appliedKind: "ok"});
    await loadPreset(out.profile);
  } catch (e) {
    ui({applying: null, applied: e.message, appliedKind: "bad"});
  }
}

// The preset in use needs files the folder lacks (a draft model, a vision tower): download them, nothing to save.
async function fetchMissing() {
  try {
    const id = await startDownload(S.profile, S.profile, {});
    ui({applying: id, applied: null});
    await finished(id);
    ui({applying: null, applied: "Downloaded. The server uses the files at its next load.", appliedKind: "ok"});
    await loadPreset(S.profile);
  } catch (e) {
    ui({applying: null, applied: e.message, appliedKind: "bad"});
  }
}

function downloading() {
  const j = job(S.ui.applying);
  if (!j) return nothing;
  return banner("", html`Downloading what the settings need: ${gb(j.done)} / ${gb(j.total)}${j.eta ? `, ${duration(j.eta)} left` : ""}.
    ${keys().length ? " The settings are saved when it is done." : ""}`);
}

export function settingsView(show) {
  if (S.st?.first_run) {
    return html`<div class="panel"><div class="body"><h3>Not set up yet</h3><p>There is no settings file yet.</p>
      <button class="btn pri" @click=${() => show("setup")}>Get started</button></div></div>`;
  }
  if (!S.settings || !S.models) return html`<p>${loading("Reading the settings")}</p>`;
  if (S.settings.error) return banner("bad", S.settings.error);
  const m = model();
  const values = {...S.settings.values, ...S.values};
  const modelRows = S.settings.rows.filter(r => !r.global && r.level === "advanced" && r.group !== "server" && requiresMet(r, values));
  const dirty = keys().length > 0;
  return html`<div class="panel"><div class="body">
      <div class="row head"><span class="small muted">Preset</span>${presets()}
        <span class="small muted">${m?.name || ""} · <span class="mono">${m ? weights() : ""}</span></span>${needs(S.files, S.rate)}</div>
      ${S.ui.stale && !S.st?.error ? banner("warn", html`<b>The settings files changed</b> since this page read them (the stats page, an editor or another
        window). Apply would not overwrite them. <button class="btn link" @click=${() => { ui({applied: null}); loadPreset(S.profile); }}>Read them again</button>
        (your changes here are dropped)`) : nothing}
      ${S.settings.notes?.length ? banner("warn", S.settings.notes.map(n => html`${n}<br>`)) : nothing}
      ${m ? html`<h4 class="first">What you want</h4>${wantBlock(m)}${estimate(S.plan)}${others(m)}` : nothing}
      ${details(S.ui.advOpen, o => { S.ui.advOpen = o; }, `${m?.name || "Model"} settings`, "only this model's",
                settingGroups(modelRows, values, source, setValue))}
      ${details(S.ui.srvOpen, o => { S.ui.srvOpen = o; }, "Server", "address, port, folder, API key", serverSettings())}
      ${details(S.ui.allOpen, o => { S.ui.allOpen = o; }, "All settings", "with where each value comes from", html`<div class="scroll">${allSettings()}</div>`)}
      ${S.settings.shipped && Object.keys(pending()).length ? banner("", html`<b>${S.profile} is a shipped preset.</b> Your changes are saved as a new preset
        <input type="text" class="name" .value=${live(S.ui.saveAs || S.settings.own_name)} @input=${e => { S.ui.saveAs = e.target.value.trim(); }}>
        and it becomes the one in use.`) : nothing}
      ${downloading()}${applyNote()}
    </div><div class="foot"><span class="note mono">${S.st?.config || ""}</span>
      <button class="btn" ?disabled=${!dirty || !!S.ui.applying} @click=${() => { ui({applied: null}); update({values: {}, serverChanges: {}}); }}>Reset</button>
      ${!dirty && !newPreset() && S.files?.bytes
        ? html`<button class="btn pri" ?disabled=${!!S.ui.applying} @click=${fetchMissing}>Download what is missing</button>`
        : html`<button class="btn pri" ?disabled=${(!dirty && !newPreset()) || !!S.ui.applying || S.files?.loading} @click=${apply}>
            ${S.files?.bytes ? "Download, then apply" : "Apply"}</button>`}</div></div>`;
}
