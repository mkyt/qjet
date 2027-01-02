// Settings: the preset in use (or another), "what you want", the model's own settings, the server's, and every
// setting of the schema (allSettings: also those no other part shows) with where its value comes from. Apply writes the files (downloading first what the settings need); the
// server applies them when the running requests finish.

import {html, nothing} from "../vendor/lit-html/lit-html.js";
import {live} from "../vendor/lit-html/directives/live.js";
import {S, ui, update} from "../store.js";
import * as api from "../api.js";
import {banner, loading, details, field, control, help, needs, estimate, settingGroups} from "../components.js";
import {gb, duration} from "../format.js";
import {requiresMet, effect, changed, missing} from "../logic.js";
import {model, pending, newPreset, loadPreset, setValue, startDownload, finished, job} from "../actions.js";
import {wantBlock} from "./want.js";
import {others, current} from "./others.js";
import {EXTRAS} from "./extras.js";
import {presetName, renameButton, renamePanel} from "./name.js";

const SOURCES = {default: "default", environment: "fixed by an environment variable"};
function source(key) {
  const e = S.settings?.env?.[key];
  const fixed = e && `fixed by ${e.env}${e.where === "server" ? " (the server's environment)" : ""}`;
  if (key in S.values || key in S.serverChanges) return fixed ? `changed here, but ${fixed}` : "changed here";
  if (fixed) return fixed;
  const s = S.settings?.sources?.[key];
  return SOURCES[s || "default"] || s;
}

// Changes to settings an environment variable fixes: saved, but they do nothing while the variable is set.
function envFixedChanges() {
  return keys().filter(k => S.settings?.env?.[k]).map(k => ({key: k, ...S.settings.env[k]}));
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

// The control of any setting, by where its change goes: another preset, the server's settings or the preset's.
function settingControl(r, values) {
  if (r.key === "profile") return presets();
  if (r.key === "server.api_key") return apiKey();
  return control(r, values[r.key], v => (r.global ? setServer : setValue)(r.key, v));
}

function serverSettings() {
  const rows = S.settings.rows.filter(r => r.global && r.level !== "dev" && r.key !== "profile");
  const values = {...S.settings.values, ...S.serverChanges};
  return html`<div class="set">${rows.filter(r => requiresMet(r, values)).map(r => field(r.label,
html`${settingControl(r, values)}${help(r)}`, source(r.key)))}</div>`;
}

// Every row of the schema, none left out: a new setting can be changed here at once (test_configurator_settings.py).
function allSettings() {
  const values = {...S.settings.values, ...S.values, ...S.serverChanges};
  const when = {now: "at once", engine: "engine reload", server: "server restart"};
  return html`<table><tr><th>Key</th><th>Value</th><th>From</th><th>Applies</th></tr>${S.settings.rows.map(r => html`
    <tr data-key=${r.key}><td title=${r.doc}><span class="mono">${r.key}</span><div class="muted">${r.label}</div></td><td>${settingControl(r, values)}</td><td>${source(r.key)}</td><td>${when[r.apply]}</td></tr>`)}</table>`;
}

const another = () => S.profile !== S.models.chosen;  // (not the one in use)
const keys = () => [...Object.keys(pending()), ...Object.keys(changed(S.serverChanges, S.settings.values))];

function applyNote() {
  if (S.ui.applied) return banner(S.ui.appliedKind || "ok", S.ui.applied);
  if (!keys().length && !another()) return nothing;
  const what = {now: html`<b>Applies at once.</b>`,
                engine: html`<b>Apply reloads the engine</b> when the running requests finish (the prefix cache is emptied).`,
                server: html`<b>Apply restarts the server</b> when the running requests finish.`}[effect(keys(), S.settings.rows, another() ? "engine" : "now")];
  const fixed = envFixedChanges();
  return banner("warn", html`${what}${S.files?.bytes ? html` It needs a download first (<b>${gb(S.files.bytes)}</b>); the server keeps the current settings meanwhile.` : nothing}${missing(S.files) === "prepare" ? " It first prepares files whose data is in the folder already: nothing to download." : nothing}
    ${fixed.length ? html`<br><b>Environment variables win over the file:</b> ${fixed.map((f, i) => html`${i ? ", " : ""}<span class="mono">${f.env}</span>`)}
      ${fixed.some(f => f.where === "server") ? "(set where the server starts: Docker's compose file, the shell or the service)" : "(set where this program started)"}.
      ${fixed.length === 1 ? "This change is saved but does nothing" : "These changes are saved but do nothing"} until the variable is removed.` : nothing}`);
}

async function apply() {
  const request = {profile: S.profile, values: pending(), server: changed(S.serverChanges, S.settings.values),
                   base: S.settings.hash, save_as: newPreset().needed ? S.ui.saveAs : undefined};
  try {
    if (missing(S.files)) {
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

// The preset in use needs files the folder lacks (a draft model, a vision tower): download or link them, nothing to save.
async function fetchMissing() {
  const done = missing(S.files) === "prepare" ? "The files are ready" : "Downloaded";
  try {
    const id = await startDownload(S.profile, S.profile, {});
    ui({applying: id, applied: null});
    await finished(id);
    ui({applying: null, applied: `${done}. The server uses the files at its next load.`, appliedKind: "ok"});
    await loadPreset(S.profile);
  } catch (e) {
    ui({applying: null, applied: e.message, appliedKind: "bad"});
  }
}

// A short try of what the server runs now (the configurator's /api/try): the output's split, tok/s, the draft's
// acceptance length, and what to change when they look wrong.
async function tryIt() {
  ui({trying: {loading: true}});
  ui({trying: await api.tryServer().catch(e => ({error: e.message}))});
}

function tryBlock() {
  const t = S.ui.trying;
  const running = S.st?.server?.state === "qjet";
  const body = !t ? nothing : t.loading ? html`<p>${loading("Sending three short requests")}</p>` : t.error ? banner("bad", t.error) : html`
    <table><tr><th>Request</th><th>Tokens</th><th>tok/s</th><th>Tokens a step</th><th>Output</th></tr>${t.results.map(r => html`
      <tr><td>${r.name}</td><td>${r.tokens ?? ""}</td><td>${r.tok_s ? r.tok_s.toFixed(0) : ""}</td>
        <td>${r.acceptance ? r.acceptance.toFixed(2) : "—"}</td>
        <td>${r.error ? r.error : r.problems?.length ? html`<span class="bad">${r.problems.join("; ")}</span>` : `ok${r.reasoning ? ", reasoning apart" : ""}`}</td></tr>`)}</table>
    <p class="small">${t.model}: ${t.tok_s ? `${t.tok_s.toFixed(0)} tok/s` : ""}${t.acceptance ? `, ${t.acceptance.toFixed(2)} tokens a step with speculative decoding` : ", no speculative decoding"}</p>
    ${t.advice.map(a => banner("warn", a))}`;
  return details(S.ui.tryOpen, o => { S.ui.tryOpen = o; }, "Try it", "three short requests to the running server", html`
    <p class="small muted">What the server runs now (apply a change first). It shows whether the answer comes out apart from the
      reasoning, the speed, and how many tokens speculative decoding gets a step (below 1.5 it is better off: Speculative decoding none).</p>
    <button class="btn" ?disabled=${!running || t?.loading} @click=${tryIt}>${running ? "Try it" : "The server is not running"}</button>${body}`);
}

function downloading() {
  const j = job(S.ui.applying);
  if (!j) return nothing;
  return banner("", html`${j.total ? html`Downloading what the settings need: ${gb(j.done)} / ${gb(j.total)}${j.eta ? `, ${duration(j.eta)} left` : ""}.` : html`Getting the files the settings need: ${j.message}.`}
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
  const dirty = keys().length > 0, unnamed = newPreset().problem !== null;
  return html`<div class="panel"><div class="body">
      <div class="row head"><span class="small muted">Preset</span>${presets()}${renameButton(dirty)}
        <span class="small muted">${m?.name || ""}</span>${needs(S.files, S.rate, S.plan)}</div>
      ${renamePanel()}
      ${S.ui.stale && !S.st?.error ? banner("warn", html`<b>The settings files changed</b> since this page read them (an editor or another
        window). Apply would not overwrite them. <button class="btn link" @click=${() => { ui({applied: null}); loadPreset(S.profile); }}>Read them again</button>
        (your changes here are dropped)`) : nothing}
      ${S.st?.temporary?.length ? banner("", html`The running server has settings that are in no file (set on its stats page or by a request):
        <span class="mono">${S.st.temporary.map(t => `${t.key} = ${t.value ?? "unset"}`).join(", ")}</span>.
        A change you apply here ends them.`) : nothing}
      ${S.settings.notes?.length ? banner("warn", S.settings.notes.map(n => html`${n}<br>`)) : nothing}
      ${m ? html`${current(m)}<h4>What you want</h4>${wantBlock(m)}${estimate(S.plan)}${others(m)}` : nothing}
      ${details(S.ui.advOpen, o => { S.ui.advOpen = o; }, `${m?.name || "Model"} settings`, "only this model's",
                settingGroups(modelRows, values, source, setValue, EXTRAS))}
      ${details(S.ui.srvOpen, o => { S.ui.srvOpen = o; }, "Server", "address, port, folder, API key, switching models by request", serverSettings())}
      ${tryBlock()}
      ${details(S.ui.allOpen, o => { S.ui.allOpen = o; }, "All settings", "every setting there is, and where its value comes from", html`<div class="scroll">${allSettings()}</div>`)}
      ${presetName()}
      ${downloading()}${applyNote()}
    </div><div class="foot">${unnamed ? html`<span class="note">Name the new preset to apply.</span>` : html`<span class="note mono">${S.st?.config || ""}</span>`}
      <button class="btn" ?disabled=${!dirty || !!S.ui.applying} @click=${() => { ui({applied: null}); update({values: {}, serverChanges: {}}); }}>Reset</button>
      ${!dirty && !another() && missing(S.files)
        ? html`<button class="btn pri" ?disabled=${!!S.ui.applying} @click=${fetchMissing}>${missing(S.files) === "prepare" ? "Prepare the files" : "Download what is missing"}</button>`
        : html`<button class="btn pri" ?disabled=${(!dirty && !another()) || unnamed || !!S.ui.applying || S.files?.loading} @click=${apply}>
            ${{download: "Download, then apply", prepare: "Prepare the files, then apply"}[missing(S.files)] || "Apply"}</button>`}</div></div>`;
}
