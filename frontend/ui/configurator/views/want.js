// "What you want": context, requests at once, images, quality. The first run and Settings both show it. The choices,
// the reasons some cannot be taken and the settings a choice becomes come from the configurator (plan.py's
// want_options and want_change: /api/want, S.want).

import {html, nothing} from "../vendor/lit-html/lit-html.js";
import {S} from "../store.js";
import {seg, field, loading, envNote} from "../components.js";
import {tokens} from "../format.js";
import {isGguf} from "../logic.js";
import {setWant, weights} from "../actions.js";

// [{value, reason}] of /api/want as a segmented control's options; a value no choice has shows as Custom.
const options = (list, label, custom) => list.map(o => ({
  value: o.value, label: custom(o.value) ? `Custom: ${label(o.value)}` : label(o.value), disabled: o.reason,
}));

export function wantBlock(m) {
  const a = S.want;
  if (!a || a.error) return html`<p class="small muted">${a?.error || loading("Reading the settings")}</p>`;
  const w = a.want;
  const ctxNote = a.ctx.find(o => o.value === w.ctx)?.note;
  const ctx = options(a.ctx, tokens, v => ![32768, 131072, 262144, 1048576].includes(v));
  const seqs = options(a.seqs, String, v => ![1, 2, 4, 8, 16, 32].includes(v));
  const quality = [{value: false, label: "Standard"}, {value: true, label: "Higher (slower)"},
                   ...(w.quality !== false && w.quality !== true ? [{value: w.quality, label: `Custom: ${w.quality}`}] : [])];
  const onOff = [{value: true, label: "On"}, {value: false, label: "Off"}];
  const reasons = [...a.ctx, ...a.seqs].filter(o => o.reason);
  return html`<div class="set">
    ${field("Context per request", html`${seg(ctx, w.ctx, v => setWant("ctx", v))}
      ${ctxNote ? html`<span class="why">${ctxNote}</span>` : nothing}${envNote("engine.max_tokens")}`)}
    ${field("Requests at once", html`${seg(seqs, w.seqs, v => setWant("seqs", v))}${envNote("engine.max_seqs")}`)}
    ${field(a.video === false ? "Images" : "Images and video", html`${seg(onOff, w.images, v => setWant("images", v))}
      ${!w.images && m.files?.mmproj && isGguf(weights()) ? html`<span class="why">${m.files.mmproj} GB less to download</span>` : nothing}${envNote("model.vision")}`)}
    ${m.quality_mode && !a.quality ? field("Quality", html`${seg(quality, w.quality, v => setWant("quality", v))}${envNote("engine.act_a4x2")}`) : nothing}
  </div>
  ${reasons.length || (m.quality_mode && a.quality) ? html`<details class="why-not"><summary class="small muted">Why some choices are off</summary>
    <ul class="small">${reasons.map(o => html`<li><b>${typeof o.value === "number" && o.value > 64 ? tokens(o.value) : o.value}</b>: ${o.reason}</li>`)}
    ${m.quality_mode && a.quality ? html`<li><b>Quality</b>: ${a.quality}</li>` : nothing}</ul></details>` : nothing}`;
}
