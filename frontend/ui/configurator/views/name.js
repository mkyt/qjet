// The name of a new preset: a shipped one stays as it is, so changes to it go into a preset the user names. The field starts
// empty, and nothing is saved without a name: it is what the presets' list, the settings and the API call the model.
// A preset of the user's can be renamed.

import {html, nothing} from "../vendor/lit-html/lit-html.js";
import {live} from "../vendor/lit-html/directives/live.js";
import {S, ui} from "../store.js";
import * as api from "../api.js";
import {nameFor, renameProblem} from "../logic.js";
import {newPreset, loadPreset} from "../actions.js";

export function presetName() {
  const {needed, problem, suggested} = newPreset();
  if (!needed) return nothing;
  const name = S.ui.saveAs || "";
  return html`<div class="banner preset-name"><b>Name your preset.</b> ${S.profile} is a shipped preset and stays as it is; your changes are saved as a new one.
    <div class="row"><input type="text" class="name" .value=${live(name)} placeholder=${S.values["model.weights"] ? "a name" : "what it is for, such as long-documents"}
        aria-label="Name of the new preset" @input=${e => ui({saveAs: e.target.value.trim()})}>
      ${suggested && suggested !== name ? html`<button class="btn link" @click=${() => ui({saveAs: suggested})}>Use ${suggested}</button>` : nothing}</div>
    <div class="small ${problem ? "bad" : "muted"}">${problem || html`Clients use it as the model's name in the API${name ? html`: <code>${S.values["model.served_model_name"] || name}</code>` : ""}.`}</div></div>`;
}

// "Rename", beside the presets' list: a preset of the user's without unsaved changes (they are for the preset shown).
export function renameButton(dirty) {
  if (S.settings.shipped || S.ui.renaming != null) return nothing;
  return html`<button class="btn link" ?disabled=${dirty || !!S.ui.applying} title=${dirty ? "Apply or reset your changes first" : ""}
    @click=${() => ui({renaming: S.profile, applied: null})}>Rename</button>`;
}

async function rename(name) {
  const old = S.profile;
  try {
    await api.rename(old, name);
    ui({renaming: null, applied: `${old} is ${name} now.`, appliedKind: "ok"});
    await loadPreset(name);
  } catch (e) {
    ui({renaming: null, applied: e.message, appliedKind: "bad"});
  }
}

export function renamePanel() {
  const name = S.ui.renaming;
  if (name == null || S.settings.shipped) return nothing;
  const taken = S.models.profiles.map(p => p.name), problem = renameProblem(name, S.profile, taken);
  const w = S.settings.values["model.weights"], known = S.models.profiles.some(p => p.source === "shipped" && p.weights === w);
  const suggested = known ? null : nameFor(w, taken);
  const go = () => problem === null && rename(name);
  return html`<div class="banner preset-name"><b>A new name for ${S.profile}</b>
    <div class="row"><input type="text" class="name" .value=${live(name)} aria-label="New name of the preset"
        @input=${e => ui({renaming: e.target.value.trim()})} @keydown=${e => { if (e.key === "Enter") go(); }}>
      <button class="btn pri" ?disabled=${problem !== null} @click=${go}>Rename</button>
      <button class="btn" @click=${() => ui({renaming: null})}>Cancel</button>
      ${suggested && suggested !== name ? html`<button class="btn link" @click=${() => ui({renaming: suggested})}>Use ${suggested}</button>` : nothing}</div>
    <div class="small ${problem ? "bad" : "muted"}">${problem || (S.settings.values["model.served_model_name"]
      ? html`The model's name in the API stays <code>${S.settings.values["model.served_model_name"]}</code>.`
      : "The model's name in the API changes with it: set the new one in your clients. The model stays loaded.")}</div></div>`;
}
