// The name of a new preset: a shipped one stays as it is, so changes to it go into a preset the user names. The field starts
// empty, and nothing is saved without a name: it is what the presets' list, the settings and the API call the model.

import {html, nothing} from "../vendor/lit-html/lit-html.js";
import {live} from "../vendor/lit-html/directives/live.js";
import {S, ui} from "../store.js";
import {newPreset} from "../actions.js";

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
