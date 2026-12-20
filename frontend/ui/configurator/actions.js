// What the views do with the API: they change S and render (update).

import * as api from "./api.js";
import {S, update} from "./store.js";
import {defaultCheckpoint, wantValues, want, changed} from "./logic.js";

export const model = (family = S.family) => (S.models?.models || []).find(m => m.family === family);
export const weights = () => S.values["model.weights"] ?? S.settings?.values?.["model.weights"] ?? defaultCheckpoint(model()).weights;
export const pending = () => changed(S.values, S.settings?.values);

export async function loadModels() {
  S.models = await api.models(S.folder);
  update();
}

// A model chosen (first run): its shipped preset, no changes.
export async function chooseFamily(family) {
  if (family === S.family) return;
  update({family, profile: model(family).default_profile, settings: null, values: {}});
  try {
    S.settings = await api.settings(S.profile);
  } catch (e) {
    S.settings = {error: e.message, rows: [], values: {}};
  }
  changed_();
}

// A preset to change (Settings): the saved values, no changes.
export async function loadPreset(profile) {
  update({settings: null, values: {}, serverChanges: {}});
  const [models, settings] = await Promise.all([api.models(S.folder), api.settings(profile).catch(e => ({error: e.message}))]);
  update({models, settings, profile: settings.profile, family: settings.family});
  changed_();
}

export function setValue(key, value) {
  S.values = {...S.values, [key]: value};
  changed_();
}

export function setWant(name, value) {
  const m = model();
  const w = want(m, S.values, S.settings?.values);
  S.values = {...S.values, ...wantValues(m, {...w, [name]: value})};
  changed_();
}

// After a change: the files it needs and the estimate, a moment later (the last change wins).
let timer = null, asked = 0;
function changed_() {
  update();
  clearTimeout(timer);
  timer = setTimeout(refreshNeeds, 350);
}

export async function refreshNeeds() {
  if (!S.family) return;
  const n = ++asked;
  update({files: {loading: true}, plan: {loading: true}});
  const fail = e => ({error: e.message});
  const [files, plan] = await Promise.all([api.files(S.profile, S.values, S.folder).catch(fail),
                                           api.plan(S.profile, S.values, S.folder).catch(fail)]);
  if (n === asked) update({files, plan});
}

// Downloads: one polling loop for all of them while any runs.
let polling = false;
export async function startDownload(label, profile, values) {
  const id = await api.download(label, profile, values, S.folder);
  pollDownloads();
  return id;
}

export async function pollDownloads() {
  if (polling) return;
  polling = true;
  try {
    for (;;) {
      S.jobs = await api.downloads().catch(() => S.jobs);
      const running = S.jobs.filter(j => j.state === "running");
      const last = running.find(j => j.rate) || S.jobs.find(j => j.rate);
      if (last) S.rate = last.rate;
      update();
      if (!running.length) break;
      await new Promise(r => setTimeout(r, 1000));
    }
  } finally {
    polling = false;
  }
  if (S.folder) await loadModels();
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
