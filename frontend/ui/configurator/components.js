// Small parts every view uses. Each returns a lit-html template; values put in a template are escaped by lit-html.

import {html, nothing} from "./vendor/lit-html/lit-html.js";
import {live} from "./vendor/lit-html/directives/live.js";
import {gb, gib, gibUp, grouped, duration, rate as mbps, oneLine} from "./format.js";
import {missing, parse, unusable} from "./logic.js";
import {S} from "./store.js";

export const pill = (kind, text) => html`<span class="pill ${kind || ""}">${text}</span>`;
export const banner = (kind, body) => html`<div class="banner ${kind || ""}">${body}</div>`;
export const loading = text => html`<span class="spin muted small">${text}</span>`;

// A segmented control: options [{value, label, disabled (a reason)}].
export function seg(options, current, pick) {
  return html`<span class="seg">${options.map(o => html`
    <button class=${o.value === current ? "on" : ""} ?disabled=${!!o.disabled} title=${o.disabled || nothing}
            @click=${() => pick(o.value)}>${o.label}</button>`)}</span>`;
}

// A radio option in a list: a box with a dot.
export const option = (selected, pick, body) => html`
  <div class="opt ${selected ? "sel" : ""}" @click=${pick}><div class="radio"></div><div class="grow">${body}</div></div>`;

export const details = (open, toggle, summary, note, body) => html`
  <details ?open=${open} @toggle=${e => toggle(e.target.open)}>
    <summary>${summary}${note ? html` <span class="muted small note">— ${note}</span>` : nothing}</summary>
    <div class="in">${body}</div></details>`;

// A label and its control, in a two-column grid (.set).
export const field = (label, control, source) => html`
  <span class="lab">${label}${source ? html`<span class="src">${source}</span>` : nothing}</span><span>${control}</span>`;

// A setting's control from its row (the schema and catalog.py's UI): change(value or null).
export function control(row, value, change) {
  const set = e => {
    const to = parse(row, e.target.value);
    e.target.setCustomValidity(to === undefined ? 'An object in JSON, such as {"key": true}' : "");
    if (to === undefined) e.target.reportValidity();
    else change(to);
  };
  const v = value ?? "";
  if (row.kind === "bool") {
    return html`<select @change=${set} .value=${live(v === "" ? "" : String(v))}>
      <option value="">default (${row.default ? "yes" : "no"})</option><option value="true">yes</option><option value="false">no</option></select>`;
  }
  if (row.choices) {
    const extra = v !== "" && !row.choices.includes(String(v)) ? [String(v)] : [];
    const name = c => row.labels?.[c] ?? c;
    return html`<select @change=${set} .value=${live(String(v))}>
      <option value="">default${row.default != null ? ` (${name(row.default)})` : ""}</option>
      ${row.choices.map(c => html`<option value=${c}>${name(c)}</option>`)}
      ${extra.map(c => html`<option value=${c}>${c} (not supported by this model)</option>`)}</select>`;
  }
  if (row.kind === "int" || row.kind === "float") {
    return html`<input type="number" class="num" .value=${live(String(v))} placeholder=${row.default ?? "auto"}
      min=${row.lo ?? nothing} max=${row.hi ?? nothing} step=${row.kind === "int" ? 1 : "any"} @change=${set}>
      ${row.unit ? html`<span class="why">${row.unit}</span>` : nothing}`;
  }
  if (row.kind === "table") {
    return html`<input type="text" class="wide mono" .value=${live(value == null ? "" : JSON.stringify(value))}
      placeholder='{"key": true}' @change=${set}>`;
  }
  const list = row.kind === "list";
  return html`<input type="text" class="wide" .value=${live(list ? (value || []).join(", ") : String(v))}
    placeholder=${row.default ?? row.auto ?? ""} @change=${set}>${list ? html` <span class="why">separated by commas</span>` : nothing}`;
}

export const help = row => (row?.help ? html`<div class="help">${row.help}</div>` : nothing);

// Settings in groups: rows [{key, label, group, ...}], values by key, source(key) the text under a label; special:
// {key: value => template}, the settings with a control of their own, across both columns.
export function settingGroups(rows, values, source, change, special = {}) {
  const groups = new Map();
  for (const r of rows) {
    if (!groups.has(r.group)) groups.set(r.group, []);
    groups.get(r.group).push(r);
  }
  return [...groups].map(([group, rs]) => html`<h4>${group}</h4><div class="set">${rs.map(r => r.key in special
    ? html`<div class="across"><div class="lab">${r.label}<span class="src">${source(r.key)}</span></div>${special[r.key](values[r.key])}</div>`
    : field(r.label, html`${control(r, values[r.key], v => change(r.key, v))}${help(r)}`, source(r.key)))}</div>`);
}

// What the settings need to download: /api/files, or {loading}.
export function needs(files, lineRate, plan) {
  if (!files) return nothing;
  if (files.loading) return loading("Checking the files these settings need");
  if (files.error) return html`${pill("bad", "cannot check")} <span class="small">${oneLine(files.error)}</span>`;
  const notes = (files.notes || []).map(n => html`<div class="small">${pill("warn", "note")} ${oneLine(n)}</div>`);
  const why = unusable(files, plan);
  if (why) return html`${pill("bad", "the server cannot use these files")} <span class="small">${why}</span>${notes}`;
  if (missing(files) === "prepare") return html`${pill("info", `${files.ready} ${files.ready === 1 ? "file" : "files"} to prepare`)}
    <span class="small">the data is in this folder already (a link is made): nothing to download</span>${notes}`;
  if (!files.bytes) return html`${pill("ok", "in this folder")} <span class="small">nothing to download</span>${notes}`;
  const short = files.free != null && files.free < files.bytes + 2 ** 30;
  return html`${pill(short ? "bad" : "info", `${gb(files.bytes)} to download`)}
    <span class="small">about ${duration(files.bytes / (lineRate || 15e6))}${files.free != null ? `, ${gb(files.free)} free` : ""}${short ? " — not enough space" : ""}</span>${notes}`;
}

// Whether a checkpoint with split experts runs here (/api/models' fit): nothing for the other models.
export function fitPill(fit) {
  if (!fit) return nothing;
  if (!fit.ok) return pill("bad", /VRAM/.test(fit.why) ? "not enough VRAM" : "not enough RAM");
  return html`${pill("ok", "runs on this PC")}<span>${gibUp(fit.need)} of free RAM</span>${fit.tok_s ? html`<span>about ${Math.round(fit.tok_s / 10) * 10} tok/s</span>` : nothing}`;
}

export const fitWhy = (fit, hint = false) => (!fit || fit.ok ? nothing : html`<div class="small">It ${fit.why}.${hint && fit.hint ? html` ${fit.hint}.` : nothing}</div>`);

// What the engine takes of the VRAM and, with its prefix cache full, of the host RAM at most, with the parts of each.
function memory(p, total) {
  const row = (name, bytes, of, parts, title) => html`<div class="mem" title=${title}><span>${name}</span> <b>${gibUp(bytes)}${of ? ` of ${gib(of)}` : ""}</b>
    <span class="small">${Object.entries(parts).map(([what, b]) => `${what} ${(b / 2 ** 30).toFixed(1)}`).join(" · ")}</span></div>`;
  return html`${p.vram ? row("VRAM", p.device, S.st?.hardware?.vram_total, p.vram, "Allocated when the engine starts") : nothing}
    ${p.ram?.most ? row("Host RAM at most", p.ram.most, total, p.ram.parts, `Once the prefix cache is full${p.experts ? "" : ", besides the server's own processes"}`) : nothing}`;
}

// What a plan that counts the free host RAM says of too little of it.
function ramShort(p) {
  const running = S.st?.server?.state === "qjet";  // (its engine holds the RAM that is not free now)
  const r = p.ram;
  if (!r?.short || (r.short === "now" && running)) return nothing;
  return banner(p.fits ? "warn" : "bad", html`It ${r.why}. ${p.fits ? `Close other programs${S.st?.hardware?.platform === "wsl" ? " in WSL2" : ""} before it loads` : "Choose a smaller checkpoint, or a shorter context"}.${r.hint ? html` ${r.hint}.` : nothing}`);
}

// The estimate of a model whose experts are split between VRAM and host RAM (moe_plan.py).
function splitEstimate(p) {
  const r = p.ram;
  return html`<div class="est"><b>Estimate</b> <span class="muted">(nothing is loaded)</span>
    <div class="kv">
      <div>Context<b>${grouped(p.max_tokens)}</b></div>
      <div>Experts in VRAM<b>${gib(p.experts.vram)} of ${gib(p.experts.all)}</b></div>
      <div>Experts in host RAM<b>${gib(p.experts.ram)}</b></div>
      <div>KV cache in all<b>${grouped(p.kv_tokens)} tokens</b></div>
      <div>Free RAM to start<b>${gibUp(r.need)}</b></div>
      ${p.tok_s ? html`<div title="One conversation, on an RTX 5090 at 400 W with a Core Ultra 9 285K">Decode<b>≈ ${Math.round(p.tok_s / 10) * 10} tok/s</b></div>` : nothing}
      <div>Fits<b>${p.fits ? "yes" : "no"}</b></div>
    </div>
    ${memory(p, r.total)}
    ${ramShort(p)}</div>`;
}

// The estimate of plan.py (nothing loaded): /api/plan, or {loading}.
export function estimate(answer) {
  if (!answer) return nothing;
  if (answer.loading) return html`<div class="est">${loading("Estimating")}</div>`;
  const p = answer.plan || {};
  const error = answer.error || p.error;
  if (error) {
    return html`<div class="est"><b>Estimate</b> <span class="muted">${p.unplanned ? "this model is sized when it loads" : oneLine(error)}</span></div>`;
  }
  if (p.experts) return splitEstimate(p);
  const dev = answer.device || {};
  return html`<div class="est"><b>Estimate</b> <span class="muted">(nothing is loaded)</span>
    <div class="kv">
      <div>Longest context<b>${grouped(p.max_tokens)}</b></div>
      <div>KV cache<b>${grouped(p.kv_tokens)} tokens</b></div>
      <div>VRAM free now<b>${gib(dev.free)}</b></div>
      <div>Fits<b>${p.fits === false ? "no" : "yes"}</b></div>
    </div>
    ${memory(p, S.st?.hardware?.ram_total)}
    ${ramShort(p)}</div>`;
}

// A download in progress: /api/downloads' job.
export function progress(job) {
  const pct = job.total ? Math.min(100, (100 * job.done) / job.total) : 0;
  return html`<div class="progress"><i style="width:${pct.toFixed(1)}%"></i></div>
    <div class="row small spread"><span><b>${gb(job.done)}</b> / ${gb(job.total)}</span>
      <span>${mbps(job.rate)}${job.eta ? ` · ${duration(job.eta)} left` : ""}</span></div>`;
}

export function hardware(h, lineRate) {
  h = h || {};
  return html`<div class="hw">
    <span>GPU <b>${h.gpu || "not found"}</b>${h.vram_total ? `, ${gib(h.vram_total)}` : ""}</span>
    <span>RAM <b>${h.ram_total ? gib(h.ram_total) : "?"}</b>${h.platform === "wsl" ? " for WSL2" : ""}</span>
    ${lineRate ? html`<span>Line ≈ <b>${mbps(lineRate)}</b></span>` : nothing}</div>`;
}

// A setting an environment variable fixes (/api/settings' env: this program's or the running server's): the files'
// value does nothing while it is set.
export function envNote(key) {
  const e = S.settings?.env?.[key];
  if (!e) return nothing;
  return html`<span class="why env">fixed by ${e.env}=${e.value ?? ""}${e.where === "server" ? " in the server's environment" : ""}</span>`;
}
