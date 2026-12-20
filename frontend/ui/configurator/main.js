// The configurator's page: the header and the view chosen. The first run starts with "Get started", later runs with
// Settings.

import {html, nothing} from "./vendor/lit-html/lit-html.js";
import {S, mount, update} from "./store.js";
import * as api from "./api.js";
import {banner} from "./components.js";
import {loadPreset, pollDownloads, watchFiles} from "./actions.js";
import {setupView, startSetup} from "./views/setup.js";
import {settingsView} from "./views/settings.js";
import {modelsView} from "./views/models.js";

const VIEWS = {setup: ["Get started", setupView], settings: ["Settings", settingsView], models: ["Models", modelsView]};

function show(view) {
  update({view});
  if (view === "setup" && !S.ui.step) startSetup();
}

function serverLine() {
  const st = S.st;
  if (!st) return "";
  if (st.first_run) return "Not set up";
  if (st.error) return "Settings error";
  const s = st.server;
  return s ? `${s.state === "qjet" ? "Server running" : "Server stopped"} · ${s.profile || "built-in defaults"} · port ${s.port}` : "";
}

// The settings file cannot be read: nothing to change here until it is fixed (the server keeps the last good one).
const broken = () => html`<div class="panel"><div class="body"><h3>The settings file has an error</h3>${banner("bad", S.st.error)}
  <p class="small spaced">Not applied: the server keeps the last settings that worked. Fix the file
  (<span class="mono">${S.st.config}</span>); this page follows when it is fixed.</p></div></div>`;

function page() {
  return html`<header>
      <b class="brand">QJet</b>
      ${Object.entries(VIEWS).map(([k, [label]]) => html`<a href="#" class=${S.view === k ? "on" : ""}
        @click=${e => { e.preventDefault(); show(k); }}>${label}</a>`)}
      <span class="state">${serverLine()}</span></header>
    <main>${S.fatal ? banner("bad", S.fatal) : S.st?.error ? broken() : S.view ? VIEWS[S.view][1](show) : nothing}</main>`;
}

async function boot() {
  mount(document.getElementById("app"), page);
  if (!api.TOKEN) return update({fatal: "Open this page from QJet: the tray menu, or the address the configurator printed."});
  try {
    S.st = await api.state();
  } catch (e) {
    return update({fatal: e.message});
  }
  const broke = !!S.st.error;
  setInterval(async () => {
    try {
      S.st = await api.state();
      if (broke && !S.st.error) location.reload();  // (the file had an error when the page opened, and is fixed)
      update();
    } catch {
      /* the configurator was closed */
    }
  }, 10000);
  if (S.st.error) return update();
  if (S.st.first_run) return show("setup");
  S.folder = S.st.server?.hf_home;
  const asked = (location.hash.match(/[#&]view=(\w+)/) || [])[1];  // (the tray app's "Models..." opens #t=...&view=models)
  show(VIEWS[asked] ? asked : "settings");
  await loadPreset(null);
  pollDownloads();
  setInterval(() => watchFiles().catch(() => {}), 3000);
}

boot();
