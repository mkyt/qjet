// The first run's last step: who can connect (address, port, API key), how a client connects, and Start (writes the
// settings file; the server applies it).

import {html, nothing} from "../vendor/lit-html/lit-html.js";
import {live} from "../vendor/lit-html/directives/live.js";
import {S, ui, update} from "../store.js";
import * as api from "../api.js";
import {seg, field, help, pill, banner} from "../components.js";
import {apiName} from "../logic.js";
import {duration} from "../format.js";

export async function enterReady() {
  ui({step: 4});
  const [addresses, port] = await Promise.all([api.addresses().catch(() => null), api.port(S.ui.host, S.ui.port)]);
  ui({addresses, portState: port});
}

const LOCAL = "127.0.0.1";

async function setHost(host) {
  if (host !== LOCAL && !S.ui.key) S.ui.key = await api.newKey();  // (others can connect: a key by default)
  ui({host});
  checkPort();
}

let portTimer = null;
function checkPort() {
  clearTimeout(portTimer);
  portTimer = setTimeout(async () => ui({portState: await api.port(S.ui.host, S.ui.port)}), 300);
}

function snippets(base, key, ctx) {
  const name = apiName(S.values, S.settings, S.ui.saveAs);
  return {
    "Claude Code": [`ANTHROPIC_BASE_URL=${base}`, key && `ANTHROPIC_API_KEY=${key}`, `ANTHROPIC_MODEL=${name}`,
                    `ANTHROPIC_DEFAULT_HAIKU_MODEL=${name}`,
                    `CLAUDE_CODE_MAX_CONTEXT_TOKENS=${ctx}`].filter(Boolean).join("\n"),
    "Codex": [`[model_providers.qjet]`, `name = "QJet"`, `base_url = "${base}/v1"`, `wire_api = "responses"`,
              key && `env_key = "QJET_API_KEY"   # and set QJET_API_KEY=${key}`].filter(Boolean).join("\n"),
    "OpenAI API": `base_url: ${base}/v1\napi_key: ${key || "anything"}\nmodel: ${name}`,
  };
}

function idle() {
  const s = S.settings?.values?.["server.idle_unload_s"];
  return s ? `The model loads at the first request and frees the VRAM after ${duration(s)} without one.`
           : "The model loads at the first request and stays loaded (Settings → Server sets a time to free the VRAM).";
}

// Off unless the user turns it on; what the settings have already is kept.
function modelSwitch() {
  const key = "server.model_switch", env = S.settings?.env?.[key];
  const on = env ? S.settings.values[key] : S.ui.modelSwitch ?? S.settings?.values?.[key];
  return html`<label class="small"><input type="checkbox" .checked=${live(!!on)} ?disabled=${!!env}
      @change=${e => ui({modelSwitch: e.target.checked})}> Requests can switch the model</label>
    ${env ? html`<span class="why env">fixed by ${env.env}</span>` : nothing}
    ${help(S.settings?.rows?.find(r => r.key === key))}`;
}

export function ready() {
  const {host, port, key} = S.ui;
  const lan = host !== LOCAL;
  const shown = host === "0.0.0.0" ? (S.ui.addresses || []).find(a => ![LOCAL, "0.0.0.0"].includes(a.address))?.address || "this-pc" : host;
  const base = `http://${shown}:${port}`;
  const all = snippets(base, key, (S.want?.want?.ctx ?? S.values["engine.max_tokens"] ?? S.settings?.values?.["engine.max_tokens"]));
  const tab = S.ui.snippet || "Claude Code";
  const addresses = S.ui.addresses || [{address: LOCAL, what: "this PC only"}, {address: "0.0.0.0", what: "all network adapters"}];
  const portPill = {free: pill("ok", "free"), qjet: pill("info", "QJet is there"), "in use": pill("bad", "in use"),
                    invalid: pill("bad", "1–65535")}[S.ui.portState] || nothing;
  return html`<h3>How should clients reach it?</h3>
    <p class="small muted">Saved to the settings file when you press Start. You can change these later in Settings.</p>
    <div class="set">
      ${field("Who can connect", seg([{value: false, label: "This PC only"}, {value: true, label: "Other devices on my network"}], lan,
                                     v => setHost(v ? "0.0.0.0" : LOCAL)))}
      ${field("Address to listen on", html`<select .value=${live(host)} @change=${e => setHost(e.target.value)}>
        ${addresses.map(a => html`<option value=${a.address}>${a.address} — ${a.what}</option>`)}</select>`)}
      ${field("Port", html`<input type="number" class="port" min="1" max="65535" .value=${live(String(port))}
        @input=${e => { S.ui.port = parseInt(e.target.value, 10) || 0; checkPort(); update(); }}> ${portPill}`)}
      ${field("API key", html`<label class="small"><input type="checkbox" .checked=${live(!!key)}
          @change=${async e => ui({key: e.target.checked ? await api.newKey() : null})}> Require an API key</label>
        <span class="why">${key ? "clients send it as their API key" : lan ? "recommended when other devices can connect" : "optional on this PC"}</span>`)}
      ${key ? field("", html`<input type="text" class="mono key" .value=${live(key)} @change=${e => ui({key: e.target.value.trim() || null})}>
        <button class="btn" @click=${async () => ui({key: await api.newKey()})}>New key</button>`) : nothing}
      ${field("Models", modelSwitch())}
    </div>
    ${lan ? banner("warn", html`${key ? html`<b>Other devices with the key can use the API.</b> The traffic is not encrypted (plain HTTP): use it on a network you trust.`
                                      : html`<b>Anyone on your network can use the API</b> and its admin page. An API key is recommended.`}
      Windows asks to allow <code>python.exe</code> through the firewall at the first start: allow it for private networks only.`) : nothing}
    ${banner("", html`Clients connect to <b><code>${base}</code></b>${host === "0.0.0.0" ? html` (or <code>http://127.0.0.1:${port}</code> on this PC)` : nothing}`)}
    <h4>Connect a client</h4>
    ${seg(Object.keys(all).map(k => ({value: k, label: k})), tab, k => ui({snippet: k}))}
    <pre>${all[tab]}</pre>
    ${S.ui.saved ? banner("ok", html`<b>Saved.</b> ${S.st?.package ? "QJet starts the server now; the tray icon shows when it is ready."
        : html`Start the server: <code>scripts/serve.sh up</code> (Docker) or <code>python frontend/server.py</code>.`}
      ${idle()}`) : nothing}`;
}
