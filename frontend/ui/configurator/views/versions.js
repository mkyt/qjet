// The version (the repository's commit) of a checkpoint, a LoRA adapter or an n-gram table: which one is in use, whether
// Hugging Face has a newer one (asked only on request), moving to it and back, and pinning one in the settings. A name without
// @REVISION stays at the version downloaded first; an update downloads beside it and is used once it is complete.

import {html, nothing} from "../vendor/lit-html/lit-html.js";
import {S, update} from "../store.js";
import * as api from "../api.js";
import {pill, banner, loading, progress} from "../components.js";
import {gb, oneLine} from "../format.js";
import {pinned, unpinned} from "../logic.js";
import {startDownload, finished, job, loadVersions, loadModels, version} from "../actions.js";

const panels = {};  // "key name" -> {open, newer: /api/newer or {loading}, job, asked (the version to delete), message}
const at = (key, name) => (panels[`${key} ${unpinned(name)}`] ??= {});  // (open still when the name is pinned)
const short = commit => commit.slice(0, 7);
const day = v => (v.date ? v.date.slice(0, 10) : `downloaded ${new Date(v.downloaded * 1000).toLocaleDateString("sv")}`);

// `use(name)` writes another name in the settings (a pinned version, or none).
export function versionLine(key, name, use) {
  const v = version(key, name);
  if (!v || S.st?.first_run || (!v.current && !v.revision && !v.versions.length)) return nothing;
  const p = at(key, name), now = v.versions.find(x => x.current);
  return html`<div class="version"><div class="meta">
      <span>Version <b class="mono">${v.current ? short(v.current) : v.revision ? v.revision.slice(0, 12) : "not downloaded"}</b>${now ? html`, ${day(now)}` : nothing}</span>
      ${v.revision ? pill("info", "pinned") : nothing}${v.fixed ? html`<span>the one this QJet was tested with</span>` : nothing}
      ${v.tested && v.current ? (v.tested === v.current ? pill("ok", "the version measured") : html`<span>QJet's figures are of version ${short(v.tested)}</span>`) : nothing}
      ${v.fixed ? nothing : html`<button class="btn link" @click=${() => { p.open = !p.open; update(); }}>${p.open ? "Close" : "Versions"}</button>`}</div>
    ${p.open && !v.fixed ? panel(key, name, v, p, use) : nothing}</div>`;
}

async function ask(key, name, p) {
  const of = `${name} ${version(key, name)?.current}`;
  Object.assign(p, {newer: {loading: true, of}, message: null});
  update();
  p.newer = {...await api.newer(key, name, S.profile, S.values, S.folder).catch(e => ({error: e.message})), of};
  update();
}

// Another version for a name without a revision: downloaded if it is not here, then recorded as the one in use.
async function move(key, name, commit, p) {
  try {
    p.message = null;
    p.job = await startDownload(`${name} ${short(commit)}`, S.profile, S.values, {key, name, commit});
    update();
    await finished(p.job);
    Object.assign(p, {newer: null, message: ["ok", `Version ${short(commit)} is in use from the next time the server loads the model.`]});
  } catch (e) {
    p.message = ["bad", `${e.message}. The version in use did not change; an update continues where it stopped.`];
  }
  p.job = null;
  await Promise.all([loadVersions(), loadModels()]);
}

async function remove(key, name, commit, p, dry) {
  const r = await api.remove(pinned(name, commit), S.folder, dry, key).catch(e => ({error: e.message}));
  p.asked = r.error || dry ? {commit, ...r} : null;
  if (!r.error && !dry) {
    p.message = ["ok", `Deleted version ${short(commit)} (${gb(r.bytes)}).`];
    await Promise.all([loadVersions(), loadModels()]);
  }
  update();
}

function newest(key, name, v, p, use) {
  const n = p.newer;
  if (!n || n.of !== `${name} ${v.current}`) return nothing;  // (asked for another version in use)
  if (n.loading) return html`<p>${loading("Asking Hugging Face")}</p>`;
  if (n.error) return banner("warn", oneLine(n.error));
  const which = html`<b class="mono">${short(n.newest.commit)}</b> (${n.newest.date.slice(0, 10)})`;
  if (n.changed && !n.changed.length) {
    return banner("ok", n.newest.commit === v.current ? "This is the newest version." : html`Up to date: the newest version ${which} has the same files for this.`);
  }
  const take = () => (v.revision ? use(pinned(name, n.newest.commit)) : move(key, name, n.newest.commit, p));
  return banner("", html`${n.changed ? "A newer version" : "The newest version"}: ${which}, ${n.download ? `${gb(n.download)} to download` : "in this folder"}.
    ${n.changed ? html`<div class="small">Other files: ${n.changed.join(", ")}</div>` : nothing}
    ${n.log?.length ? html`<ul>${n.log.map(c => html`<li>${c.date.slice(0, 10)} ${c.title}</li>`)}</ul>` : nothing}
    <div class="row"><button class="btn" ?disabled=${!!p.job} @click=${take}>${v.revision ? "Pin this one instead" : n.download ? "Download and use it" : "Use it"}</button>
      <span class="small muted">The version in use stays in the folder, to go back to or to delete.</span></div>`);
}

function panel(key, name, v, p, use) {
  const j = p.job && job(p.job), others = v.versions.filter(x => !x.current);
  return html`<div class="versions">
    <div class="row"><button class="btn" ?disabled=${p.newer?.loading || !!p.job} @click=${() => ask(key, name, p)}>Check for a newer version</button>
      ${v.revision ? html`<button class="btn" @click=${() => use(unpinned(name))}>Unpin</button>`
        : v.current ? html`<button class="btn" title="Writes @${short(v.current)}… in the preset" @click=${() => use(pinned(name, v.current))}>Pin this version</button>` : nothing}
      <span class="small muted">${v.revision ? "The preset names this version: it is the same on every PC." : "It never changes by itself. Pin it to get the same one on another PC."}</span></div>
    ${p.message ? banner(...p.message) : nothing}${j ? progress(j) : nothing}${newest(key, name, v, p, use)}
    ${others.length ? html`<h4>Other versions in this folder</h4><div class="grp">${others.map(x => html`
      <div class="ck"><div><div class="nm mono">${short(x.commit)}</div><div class="meta"><span>${day(x)}</span><span>${gb(x.bytes)}</span>${x.commit === v.tested ? pill("ok", "the version measured") : nothing}</div>
          ${p.asked?.commit !== x.commit ? nothing : p.asked.error ? banner("bad", p.asked.error) : banner("warn", html`Deletes the files of version ${short(x.commit)} (${gb(p.asked.bytes)};
            what other versions share stays). ${p.asked.presets?.length ? html`Pinned by <b>${p.asked.presets.join(", ")}</b>. ` : nothing}
            <div class="row"><button class="btn danger" @click=${() => remove(key, name, x.commit, p, false)}>Delete ${gb(p.asked.bytes)}</button>
              <button class="btn" @click=${() => { p.asked = null; update(); }}>Keep</button></div>`)}</div>
        <div class="act"><button class="btn" ?disabled=${!!p.job} @click=${() => (v.revision ? use(pinned(name, x.commit)) : move(key, name, x.commit, p))}>Use</button>
          <button class="btn" ?disabled=${!!p.job} @click=${() => remove(key, name, x.commit, p, true)}>Delete</button></div></div>`)}</div>` : nothing}</div>`;
}
