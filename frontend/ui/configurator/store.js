// The page's state and its rendering: views are functions of S (lit-html templates); update() changes S and renders
// again (once per task, however many updates). lit-html changes only the parts of the page that differ, so inputs
// keep their focus and what is typed in them.

import {render} from "./vendor/lit-html/lit-html.js";

export const S = {
  view: null,            // "setup" | "settings" | "models"
  st: null,              // /api/state: {config, first_run, package, hardware, error, server}
  folders: null,         // /api/folders: [{path, exists, free, models, links}]
  folder: null,          // the models folder (HF_HOME) chosen
  models: null,          // /api/models: {models: [...], profiles, chosen}
  family: null,          // the model chosen (a family: qwen3_5, ...)
  profile: null,         // its preset
  settings: null,        // /api/settings of the preset: {values, sources, rows, hash, shipped, own_name, notes}
  values: {},            // changes to the preset's settings, not saved yet
  serverChanges: {},     // changes to the server's settings ([server]), not saved yet
  files: null,           // what the settings need to download: /api/files, or {loading}
  plan: null,            // the estimate: /api/plan, or {loading}
  want: null,            // "what you want" and its choices: /api/want (plan.py's want_options), or {error}
  versions: [],          // the versions of the names the settings use: /api/versions
  rate: null,            // the line's speed seen in the last download (bytes/s)
  jobs: [],              // /api/downloads
  ui: {},                // the page's own state (open panels, the step of the first run, messages, ...)
};

let root = null, view = null, queued = false;

export function mount(element, fn) {
  root = element;
  root.replaceChildren();  // (the "Loading" of index.html)
  view = fn;
  update();
}

export function update(patch) {
  if (patch) Object.assign(S, patch);
  if (queued || !root) return;
  queued = true;
  queueMicrotask(() => {
    queued = false;
    render(view(), root);
  });
}

// Changes to the page's own state (S.ui), then a render.
export function ui(patch) {
  Object.assign(S.ui, patch);
  update();
}
