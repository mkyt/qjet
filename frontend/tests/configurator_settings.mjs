// Every setting can be changed in the configurator: renders the page's Settings view (without a DOM) for each model's
// settings, finds the row of each setting in "All settings", types a value into its control, and prints the changes
// the page would save. Input (a JSON file, from test_configurator_settings.py): {family: {settings, models, texts}}.
import {readFileSync} from "node:fs";
import assert from "node:assert/strict";

globalThis.document = {createComment: () => ({}), createTreeWalker: () => ({})};
globalThis.location = {search: "", hash: "", pathname: "/", href: "http://127.0.0.1/"};
globalThis.history = {replaceState() {}};
globalThis.fetch = async () => ({ok: true, status: 200, json: async () => ({key: "new-key", error: "not here"}), text: async () => "{}"});

const {S} = await import("../ui/configurator/store.js");
const {settingsView} = await import("../ui/configurator/views/settings.js");

// The templates in a value, outermost first: {strings, values}.
function* templates(v) {
  if (Array.isArray(v)) for (const x of v) yield* templates(x);
  else if (v?.strings && v.values) {
    yield v;
    yield* templates(v.values);
  }
}

// The values bound to an attribute (or event) of a template and those in it.
function bound(template, name) {
  return [...templates(template)].flatMap(t => t.values.filter((_, i) => t.strings[i].trimEnd().endsWith(`${name}=`)));
}

const out = {};
for (const [family, {settings, models, texts}] of Object.entries(JSON.parse(readFileSync(process.argv[2], "utf8")))) {
  Object.assign(S, {family, profile: settings.profile, settings, models, st: {}, values: {}, serverChanges: {}});
  const rows = new Map();
  for (const t of templates(settingsView(() => {}))) {
    if (t.strings[0].includes("data-key=")) rows.set(t.values[0], t);
  }
  assert.deepEqual([...rows.keys()].sort(), settings.rows.map(r => r.key).sort(), `${family}: "All settings" has every setting`);
  for (const [key, row] of rows) {
    const [change] = bound(row, "@change");
    assert.ok(change, `${key}: no control to change it (components.js control)`);
    if (key === "profile") continue;  // (reads another preset)
    await change({target: {value: texts[key], checked: true, setCustomValidity() {}, reportValidity() {}}});
    assert.ok(key in S.values || key in S.serverChanges, `${key}: its control changes nothing`);
  }
  out[family] = {values: S.values, server: S.serverChanges};
}
process.stdout.write(JSON.stringify(out), () => process.exit(0));
