// What the views do with the API: they change S and render (update).

import * as api from "./api.js";
import {S, update} from "./store.js";
import {defaultCheckpoint, startCheckpoint, changed, needsName, nameFor, presetFor, presetNameProblem, parseLora, parseTable, parseDraft, fullName} from "./logic.js";

export const model = (family = S.family) => (S.models?.models || []).find(m => m.family === family);
export const weights = () => S.values["model.weights"] ?? S.settings?.values?.["model.weights"] ?? defaultCheckpoint(model()).weights;
export const pending = () => changed(S.values, S.settings?.values);

// The name of the new preset the changes are saved as: {needed, problem (null: a good name), suggested}. A preset of other
// weights has a name to offer, theirs; changed settings do not say what they are for.
export function newPreset() {
  if (!needsName(S.values, S.settings)) return {needed: false, problem: null};
  const taken = (S.models?.profiles || []).map(p => p.name), w = pending()["model.weights"];
  return {needed: true, problem: presetNameProblem(S.ui.saveAs, taken), suggested: w ? nameFor(w, taken) : null};
}

export async function loadModels() {
  S.models = await api.models(S.folder);
  update();
}

// A model chosen (first run): its shipped preset, no changes.
export async function chooseFamily(family) {
  if (family === S.family) return;
  const m = model(family), w = (S.st?.first_run ? startCheckpoint(m) : defaultCheckpoint(m)).weights;
  S.ui.saveAs = "";
  update({family, settings: null, values: {}, want: null});
  await fromPreset(presetFor(m, w), w);
}

// The settings of a shipped preset with these weights.
async function fromPreset(profile, w) {
  S.profile = profile;
  try {
    S.settings = await api.settings(profile);
  } catch (e) {
    S.settings = {error: e.message, rows: [], values: {}};
  }
  const {"model.weights": _, ...values} = S.values;
  S.values = w === S.settings.values["model.weights"] ? values : {...values, "model.weights": w};
  changed_();
}

// Other weights of the model: in the first run with the preset of their format, in Settings in the preset shown.
export async function chooseWeights(w) {
  const to = presetFor(model(), w);
  if (S.st?.first_run && to !== S.profile) await fromPreset(to, w);
  else setValue("model.weights", w);
}

// A preset to change (Settings): the saved values, no changes.
export async function loadPreset(profile) {
  S.ui.stale = false;
  S.ui.saveAs = "";
  S.ui.renaming = null;
  update({settings: null, values: {}, serverChanges: {}, want: null});
  const [models, settings] = await Promise.all([api.models(S.folder), api.settings(profile).catch(e => ({error: e.message}))]);
  update({models, settings, profile: settings.profile, family: settings.family});
  changed_();
}

export function setValue(key, value) {
  S.values = {...S.values, [key]: value};
  changed_();
}

// The value of a setting as the page shows it: changed here, else the preset's.
export const shown = key => S.values[key] !== undefined ? S.values[key] : S.settings?.values?.[key];

// A choice of "what you want": the settings it changes come from the configurator (plan.py's want_change).
export async function setWant(name, value) {
  const n = ++wantAsked;
  try {
    const r = await api.want(S.profile, S.values, {name, value});
    if (n !== wantAsked) return;
    S.values = {...S.values, ...r.changes};
    S.want = r;
  } catch (e) {
    S.want = {error: e.message};
  }
  changed_(false);
}

// "What you want" of the preset and the changes, with the choices this PC and these weights take (/api/want).
let wantAsked = 0;
export async function refreshWant() {
  if (!S.profile || !S.settings || S.settings.error) return;
  const n = ++wantAsked;
  const r = await api.want(S.profile, S.values).catch(e => ({error: e.message}));
  if (n === wantAsked) update({want: r});
}

// After a change: "what you want" at once, the files it needs and the estimate a moment later (the last change wins).
let timer = null, asked = 0;
function changed_(want = true) {
  update();
  if (want) refreshWant();
  clearTimeout(timer);
  asked++;  // (an answer on its way is for the settings before this change)
  if (S.family) update({files: {loading: true}});  // (Apply waits: what the settings before needed says nothing of these)
  timer = setTimeout(refreshNeeds, 350);
}

// The versions (commits) in the folder of the names the settings use: /api/versions.
export const version = (key, name) => S.versions.find(v => v.key === key && v.name === name);

export async function loadVersions() {
  const value = shown;
  const items = [["model.weights", weights()], ...parseLora(value("model.lora")).map(r => ["model.lora", fullName(r)]),
                 ...parseTable(value("model.ple_table")).map(r => ["model.ple_table", fullName(r)]),
                 ...parseDraft(value("model.draft_model")).map(r => ["model.draft_model", fullName(r)])].map(([key, name]) => ({key, name}));
  const versions = await api.versions(items, S.folder).catch(() => null);
  if (versions) update({versions});
}

export async function refreshNeeds() {
  if (!S.family) return;
  loadVersions();
  const n = ++asked;
  update({files: {loading: true}, plan: {loading: true}});
  const fail = e => ({error: e.message});
  const [files, plan] = await Promise.all([api.files(S.profile, S.values, S.folder).catch(fail),
                                           api.plan(S.profile, S.values, S.folder).catch(fail)]);
  if (n === asked) update({files, plan});
}

// Downloads: one polling loop for all of them while any runs.
let polling = false, started = 0;
export async function startDownload(label, profile, values, version) {
  const id = await api.download(label, profile, values, S.folder, version);
  started++;
  pollDownloads();
  return id;
}

export async function pollDownloads() {
  if (polling) return;
  polling = true;
  try {
    for (;;) {
      const before = started;
      S.jobs = await api.downloads().catch(() => S.jobs);
      const running = S.jobs.filter(j => j.state === "running");
      const last = running.find(j => j.rate) || S.jobs.find(j => j.rate);
      if (last) S.rate = last.rate;
      update();
      if (!running.length && before === started) break;  // (else: a download that started meanwhile)
      await new Promise(r => setTimeout(r, 1000));
    }
  } finally {
    polling = false;
  }
  if (S.folder) await loadModels();
  refreshNeeds();  // (what was missing is here now)
}

export const job = id => S.jobs.find(j => j.id === id);

// Waits for a download to end: resolves when done, rejects when it failed or was stopped.
export function finished(id) {
  return new Promise((resolve, reject) => {
    const tick = () => {
      const j = job(id);
      if (j && j.state === "done") return resolve(j);
      if (j && j.state !== "running") return reject(new Error(j.message || `the download ${j.state}`));
      setTimeout(tick, 1000);
    };
    tick();
  });
}

// Removing a checkpoint from the folder: first what it deletes (S.ui.removing), then, confirmed, the deletion.
export async function askRemove(weights) {
  S.ui.removing = {weights, loading: true};
  update();
  const r = await api.remove(weights, S.folder, true).catch(e => ({error: e.message}));
  if (S.ui.removing?.weights === weights) S.ui.removing = {weights, ...r};
  update();
}

export async function confirmRemove() {
  const {weights} = S.ui.removing || {};
  if (!weights) return;
  S.ui.removing = {weights, loading: true, deleting: true};
  update();
  const r = await api.remove(weights, S.folder, false).catch(e => ({error: e.message}));
  S.ui.removing = r.error ? {weights, ...r} : null;
  S.ui.removed = r.error ? null : {weights, bytes: r.bytes};
  S.folders = null;  // (what the folders hold changed)
  await loadModels();
}

// The files changed while the page is open (an editor, another window): with nothing changed here,
// the page reads them again; with changes, it says so (Apply would refuse: the hash differs) and offers to reload.
export async function watchFiles() {
  if (S.view !== "settings" || !S.settings?.hash || S.ui.applying) return;
  if (S.st?.error) {  // (the file had an error: is it fixed?)
    S.st = await api.state().catch(() => S.st);
    if (!S.st.error) await loadPreset(null);
    return update();
  }
  const r = await api.hash(S.profile).catch(() => null);
  if (!r) return;
  if (S.st && JSON.stringify(r.temporary) !== JSON.stringify(S.st.temporary)) {  // (the running server's own settings)
    S.st.temporary = r.temporary;
    update();
  }
  if (r.all !== S.ui.allFiles) {  // (any settings file: one with an error shows at once)
    const first = S.ui.allFiles === undefined;
    S.ui.allFiles = r.all;
    if (!first) {
      S.st = await api.state().catch(() => S.st);
      if (S.st.error) return update();
    }
  }
  if (r.hash === S.settings.hash) return;
  if (Object.keys(pending()).length || Object.keys(changed(S.serverChanges, S.settings.values)).length) {
    if (!S.ui.stale) {
      S.ui.stale = true;
      update();
    }
    return;
  }
  S.ui.stale = false;
  S.st = await api.state().catch(() => S.st);
  if (S.st.error) return update();  // (the page says what is wrong; the server keeps its last good settings)
  S.ui.applied = S.ui.applied || "The settings files changed; this page shows them as they are now.";
  S.ui.appliedKind = S.ui.appliedKind || "ok";
  // (the preset in use shown: the one in use now, which the file may have changed; another: it, unless removed)
  const followed = !S.models || S.profile === S.models.chosen;
  const profiles = (await api.models(S.folder).catch(() => null))?.profiles || [];
  await loadPreset(!followed && profiles.some(p => p.name === S.profile) ? S.profile : null);
}

// A checkpoint from the Models view: Settings with the shipped preset for it and the checkpoint chosen (Apply saves
// it as a preset of the user's, unless it is the shipped one's own).
export async function useCheckpoint(family, w, show) {
  show("settings");
  await loadPreset(presetFor(model(family), w));
  if (w !== S.settings?.values?.["model.weights"]) setValue("model.weights", w);
}

// The checkpoint the server runs (the chosen preset's), to mark it in lists.
export const inUse = () => S.models?.profiles?.find(p => p.name === S.models.chosen)?.weights;
