// "What you want": context, requests at once, images, quality. The first run and Settings both show it; the choices
// become the model's settings (logic.wantValues).

import {html, nothing} from "../vendor/lit-html/lit-html.js";
import {S} from "../store.js";
import {seg, field} from "../components.js";
import {tokens} from "../format.js";
import {want, contextChoices, seqChoices, needsHostRam, isGguf} from "../logic.js";
import {setWant, weights} from "../actions.js";

export function wantBlock(m) {
  const w = want(m, S.values, S.settings?.values);
  const ram = S.st?.hardware?.ram_total;
  const ctx = contextChoices(m).map(v => ({
    value: v, label: tokens(v),
    disabled: needsHostRam(m, v) && ram && ram < 30e9 ? "needs about 16 GiB of host RAM" : null,
  }));
  const onOff = [{value: true, label: "On"}, {value: false, label: "Off"}];
  return html`<div class="set">
    ${field("Context per request", html`${seg(ctx, w.ctx, v => setWant("ctx", v))}
      ${needsHostRam(m, w.ctx) ? html`<span class="why">keeps the KV cache in about 15 GiB of host RAM</span>` : nothing}`)}
    ${field("Requests at once", seg(seqChoices(m).map(v => ({value: v, label: String(v)})), w.seqs, v => setWant("seqs", v)))}
    ${field("Images and video", html`${seg(onOff, w.images, v => setWant("images", v))}
      ${!w.images && m.files?.mmproj && isGguf(weights()) ? html`<span class="why">${m.files.mmproj} GB less to download</span>` : nothing}`)}
    ${m.quality_mode && !isGguf(weights()) ? field("Quality", seg([{value: false, label: "Standard"}, {value: true, label: "Higher (slower)"}],
                                                                 w.quality, v => setWant("quality", v))) : nothing}
  </div>`;
}
