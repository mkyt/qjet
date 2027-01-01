// The configurator's HTTP API (frontend/configurator.py). Every request carries the token the page was opened with
// (in the URL after "#t="), so no other page in the browser can use the API.

export const TOKEN = (location.hash.match(/[#&]t=([^&]+)/) || [])[1] || "";

async function call(path, body) {
  const r = await fetch(path, {
    method: body === undefined ? "GET" : "POST",
    headers: {"X-QJet-Token": TOKEN, "Content-Type": "application/json"},
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  const data = await r.json().catch(() => ({error: `HTTP ${r.status}`}));
  if (!r.ok) throw new Error(data.error || `HTTP ${r.status}`);
  return data;
}

const q = params => new URLSearchParams(Object.entries(params).filter(([, v]) => v != null && v !== "")).toString();

// GET
export const state = () => call("/api/state");
export const folders = path => call("/api/folders?" + q({path}));
export const models = folder => call("/api/models?" + q({folder}));
export const settings = profile => call("/api/settings?" + q({profile}));
export const hash = profile => call("/api/hash?" + q({profile}));
export const downloads = () => call("/api/downloads").then(r => r.downloads);
export const addresses = () => call("/api/addresses").then(r => r.addresses);
export const search = (base, text, kind) => call("/api/search?" + q({base, q: text, kind}));

// POST. `values` are a preset's settings by key ({"engine.max_tokens": 131072}); null means "the default".
export const plan = (profile, values, folder) => call("/api/plan", {profile, values, folder});
export const want = (profile, values, change) => call("/api/want", {profile, values, change});
export const files = (profile, values, folder) => call("/api/files", {profile, values, folder});
export const versions = (items, folder) => call("/api/versions", {items, folder}).then(r => r.versions);
export const newer = (key, name, profile, values, folder) => call("/api/newer", {key, name, profile, values, folder});
export const checkExtra = (key, name, family, folder) => call("/api/check_extra", {key, name, family, folder});
export const check = (weights, folder, allQuants) => call("/api/check", {weights, folder, all_quants: !!allQuants});
export const download = (label, profile, values, folder, version) => call("/api/download", {label, profile, values, folder, version}).then(r => r.id);
export const stopDownload = id => call("/api/download/stop", {id});
export const remove = (weights, folder, dry, key) => call("/api/remove", {weights, folder, dry, key});
export const rename = (profile, name) => call("/api/rename", {profile, name});
export const save = request => call("/api/save", request);
export const pickFolder = folder => call("/api/pick_folder", {folder}).then(r => {
  if (r.error) throw new Error(r.error);
  return r.path;
});
export const port = (host, number) => call("/api/port", {host, port: number}).then(r => r.state);
export const tryServer = () => call("/api/try", {});
export const newKey = () => call("/api/key", {}).then(r => r.key);
