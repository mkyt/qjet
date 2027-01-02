// The configurator page's settings logic (frontend/ui/configurator/logic.js): node --test (test_configurator.py).
// "What you want" is plan.py's (test_plan.py).
import {test} from "node:test";
import assert from "node:assert/strict";
import * as L from "../ui/configurator/logic.js";

const qwen4 = {checkpoints: [{weights: "w"}]};
const qwen27 = {checkpoints: [{weights: "a"}, {weights: "b", default: true}]};

test("the default checkpoint", () => {
  assert.equal(L.defaultCheckpoint(qwen27).weights, "b");
  assert.equal(L.defaultCheckpoint(qwen4).weights, "w");
});

test("requires", () => {
  const row = r => ({requires: r});
  assert.ok(L.requiresMet({}, {}));
  assert.ok(L.requiresMet(row({"engine.kv_ram_gib": ">0"}), {"engine.kv_ram_gib": 12}));
  assert.ok(!L.requiresMet(row({"engine.kv_ram_gib": ">0"}), {"engine.kv_ram_gib": null}));
  assert.ok(L.requiresMet(row({"model.vision": "!off"}), {"model.vision": "host"}));
  assert.ok(!L.requiresMet(row({"model.vision": "!off"}), {"model.vision": "off"}));
  assert.ok(L.requiresMet(row({"engine.spec": "dspine"}), {"engine.spec": "dspine"}));
});

test("changes, their effect, parsing", () => {
  assert.deepEqual(L.changed({a: 1, b: null, c: null, d: 2}, {a: 1, b: 5, d: 3}), {b: null, d: 2});
  const rows = [{key: "x", apply: "now"}, {key: "y", apply: "engine"}, {key: "z", apply: "server"}];
  assert.equal(L.effect([], rows), "now");
  assert.equal(L.effect(["x"], rows), "now");
  assert.equal(L.effect(["x", "y"], rows), "engine");
  assert.equal(L.effect(["y", "z"], rows), "server");
  assert.equal(L.effect(["x"], rows, "engine"), "engine");
  assert.equal(L.parse({kind: "int"}, "12"), 12);
  assert.equal(L.parse({kind: "int"}, ""), null);
  assert.equal(L.parse({kind: "float"}, "1.5"), 1.5);
  assert.equal(L.parse({kind: "bool"}, "false"), false);
  assert.equal(L.parse({kind: "str"}, "abc"), "abc");
  assert.deepEqual(L.parse({kind: "table"}, '{"a": {"b": true}}'), {a: {b: true}});
  assert.equal(L.parse({kind: "table"}, ""), null);
  for (const bad of ["{a: 1}", "[1]", "3", "null", '{"a": {"b": null}}']) assert.equal(L.parse({kind: "table"}, bad), undefined);
  assert.deepEqual(L.changed({a: ["x"], b: {c: 1}, d: ["y"]}, {a: ["x"], b: {c: 1}, d: ["x"]}), {d: ["y"]});
});

test("a number of tokens as typed", () => {
  for (const [text, n] of [["393216", 393216], ["393,216", 393216], [" 384K ", 393216], ["384 k", 393216], ["0.5M", 524288], ["1m", 1048576]])
    assert.equal(L.parseTokens(text), n, text);
  for (const bad of ["", null, "abc", "12x", "-5", "1.2.3", "K"]) assert.equal(L.parseTokens(bad), undefined, String(bad));
});

test("repositories", () => {
  assert.equal(L.repoOf("https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/tree/main"), "unsloth/Qwen3.8-27B-GGUF");
  assert.equal(L.repoOf(" hf.co/a/b/ ".replace("hf.co", "https://hf.co")), "a/b");
  assert.equal(L.repoOf("owner/name"), "owner/name");
  for (const [text, w] of [["o/m", "o/m"], [" o/m:Q4 ", "o/m:Q4"], ["https://huggingface.co/o/m", "o/m"], ["https://hf.co/o/m/tree/main", "o/m"],
                           ["https://huggingface.co/o/m/blob/main/sub/m-1.8-NVFP4.basalt", "o/m:m-1.8-NVFP4.basalt"],
                           ["https://huggingface.co/o/m/resolve/abc/m-UD-Q4_K_XL.gguf?download=true", "o/m@abc:UD-Q4_K_XL"]])
    assert.equal(L.weightsOf(text), w);
});

test("the API name and the checkpoint a first run starts with", () => {
  const settings = {profile: "a-gguf", shipped: true, values: {x: 1}};
  assert.equal(L.apiName({x: 1}, settings), "a-gguf");
  assert.equal(L.apiName({x: 1}, settings, "agents"), "a-gguf");
  assert.equal(L.apiName({x: 2}, settings, "agents"), "agents");  // (saved as the user's own)
  assert.equal(L.apiName({x: 2}, {...settings, shipped: false}, "agents"), "a-gguf");
  assert.equal(L.apiName({x: 2}, {...settings, values: {"model.served_model_name": "mine"}}), "mine");
  const m = {checkpoints: [{weights: "nv", profile: "a-nvfp4"}, {weights: "o/m-GGUF:Q4", profile: "a-gguf"}],
             profiles: {safetensors: "a-nvfp4", gguf: "a-gguf"}};
  for (const [w, p] of [["nv", "a-nvfp4"], ["o/m-GGUF@abc:Q4", "a-gguf"], ["x/y:Q8", "a-gguf"], ["x/y", "a-nvfp4"],
                        ["C:\\m\\y.gguf", "a-gguf"], ["C:\\m\\y.basalt", "a-gguf"], ["/m/y.basalt", "a-gguf"], ["C:\\m\\y", "a-nvfp4"]]) assert.equal(L.presetFor(m, w), p);
  assert.deepEqual(L.parse({kind: "list"}, "a, b,,"), ["a", "b"]);
  assert.equal(L.apiName({}, null), "qjet");
  const c = (weights, ok, more) => ({weights, fit: ok == null ? null : {ok}, ...more});
  const start = checkpoints => L.startCheckpoint({checkpoints}).weights;
  assert.equal(start([c("a", null, {default: true}), c("b")]), "a");
  assert.equal(start([c("a", false, {default: true}), c("b", true), c("d", true, {present: true})]), "d");
  assert.equal(start([c("a", false, {default: true}), c("b", false)]), "a");
  assert.deepEqual(L.sizeRange([{checkpoints: [c("a", null, {size_gb: 17.4})]}, {checkpoints: [c("b", null, {size_gb: 63.3})]}]), [17, 64]);
  assert.equal(L.sizeRange(null), null);
});

test("the name of a new preset", () => {
  assert.equal(L.needsName({x: 1}, {shipped: true, values: {x: 1}}), false);
  assert.equal(L.needsName({x: 2}, {shipped: true, values: {x: 1}}), true);
  assert.equal(L.needsName({x: 2}, {shipped: false, values: {x: 1}}), false);
  assert.equal(L.presetNameProblem("", []), "");
  assert.equal(L.presetNameProblem(undefined, []), "");
  assert.equal(L.presetNameProblem("agents-2.5_x", ["agents"]), null);
  assert.match(L.presetNameProblem("my agents", []), /Letters/);
  assert.match(L.presetNameProblem("-x", []), /Letters/);
  assert.match(L.presetNameProblem("Agents", ["agents"]), /already/);
  assert.equal(L.renameProblem("a", "a", ["a", "b"]), "");
  assert.equal(L.renameProblem("A", "a", ["a", "b"]), null);
  assert.match(L.renameProblem("B", "a", ["a", "b"]), /already/);
  for (const [w, name] of [["huihui/Qwen3.8-27B-abliterated-NVFP4", "qwen3.8-27b-abliterated-nvfp4"],
                           ["huihui/Qwen3.8-27B-abliterated-NVFP4@abc123", "qwen3.8-27b-abliterated-nvfp4"],
                           ["unsloth/Qwen4-35B-A3B-GGUF@abc:UD-Q5_K_XL", "qwen4-35b-a3b-ud-q5_k_xl"],
                           ["C:\\models\\My Tune.Q4_K_M.gguf", "my-tune.q4_k_m"], ["/hf/tuned/", "tuned"], ["/hf/Tune-NVFP4.basalt", "tune-nvfp4"],
                           ["a/M-Basalt:NVFP4", "m-basalt-nvfp4"], ["a/M-Basalt:M-1.8-NVFP4.basalt", "m-basalt-m-1.8-nvfp4"],
                           ["a/M.basalt", "m"], ["quasar", "quasar"]])
    assert.equal(L.nameFor(w, []), name);
  assert.equal(L.nameFor("a/Tuned", ["tuned"]), "a-tuned");  // (taken: with the owner's name)
  assert.equal(L.nameFor("a/Tuned", ["tuned", "a-tuned"]), null);
  assert.equal(L.nameFor("/hf/tuned", ["tuned"]), null);
});

test("LoRA adapters: the text of the settings and its parts", () => {
  const text = "a/b,a/b@rev:sub/dir*0.5,/hf/my.gguf*-1";
  const rows = L.parseLora(text);
  assert.deepEqual(rows, [{name: "a/b", which: "", scale: ""}, {name: "a/b@rev", which: "sub/dir", scale: "0.5"},
                          {name: "/hf/my.gguf", which: "", scale: "-1"}]);
  assert.equal(L.formatLora(rows), text);
  assert.deepEqual(L.parseLora(null), []);
  // An entry not filled in, one that cannot be written, and the default strength stay out.
  assert.equal(L.formatLora([{name: "", which: "", scale: ""}, {name: "/a,b", which: "", scale: ""}, {name: "a/b", which: "x.gguf", scale: "1"}]), "a/b:x.gguf");
  assert.match(L.nameProblem({name: "/a*b", which: "", scale: ""}), /asterisk/);
  assert.match(L.nameProblem({name: "a/b", which: "", scale: "1e-7"}), /number/);
  assert.equal(L.nameProblem({name: "", which: "", scale: ""}), null);
  // (what follows the colon belongs to a repository: a path has none)
  assert.equal(L.fullName({name: "C:\\loras\\x", which: "y", scale: ""}), "C:\\loras\\x");
});

test("names pasted from Hugging Face and Windows", () => {
  const parts = (t, table) => { const p = L.nameParts(t, table); return [p.name, p.which, p.scale]; };
  assert.deepEqual(parts("https://huggingface.co/a/b"), ["a/b", "", ""]);
  assert.deepEqual(parts("https://huggingface.co/a/b/blob/main/step-1/adapter_model.safetensors"), ["a/b", "step-1", ""]);
  assert.deepEqual(parts("https://huggingface.co/a/b/resolve/main/adapter_config.json?download=true"), ["a/b", "", ""]);
  assert.deepEqual(parts("hf.co/a/b/blob/0123abc/x%20y.gguf"), ["a/b@0123abc", "x y.gguf", ""]);
  assert.deepEqual(parts(" a/b:dir * 0.7 "), ["a/b", "dir", "0.7"]);
  assert.deepEqual(parts('"C:\\loras\\my adapter"'), ["C:\\loras\\my adapter", "", ""]);
  assert.ok(L.isRepo("a/b@rev") && !L.isRepo("/hf/x") && !L.isRepo("C:\\x") && !L.isRepo("./a"));
});

test("a name with and without its version", () => {
  assert.equal(L.pinned("a/b:Q4", "c1"), "a/b@c1:Q4");
  assert.equal(L.pinned("a/b@old:Q4", "c1"), "a/b@c1:Q4");
  assert.equal(L.pinned("a/b", "c1"), "a/b@c1");
  assert.equal(L.unpinned("a/b@c1:x@y.gguf"), "a/b:x@y.gguf");
  assert.equal(L.unpinned("gdnfp4"), "gdnfp4");
});

test("the n-gram table", () => {
  assert.deepEqual(L.parseTable("unsloth/Qwen4-35B-A3B-GGUF:UD-Q6_K"), [{name: "unsloth/Qwen4-35B-A3B-GGUF", which: "UD-Q6_K", scale: ""}]);
  assert.equal(L.formatTable(L.parseTable("a/b@rev:Q8_0")), "a/b@rev:Q8_0");
  assert.equal(L.formatTable(L.parseTable("/hf/tables/ple.gguf")), "/hf/tables/ple.gguf");
  assert.equal(L.formatTable([]), "");
  // a DFlash 2 drafter: the repository or a folder, whatever page of it was pasted
  for (const t of ["a/b", "https://huggingface.co/a/b/blob/main/model.safetensors", "https://huggingface.co/a/b"]) assert.equal(L.formatTable(L.parseDraft(t)), "a/b");
  assert.equal(L.formatTable(L.parseDraft("a/b@rev")), "a/b@rev");
  assert.equal(L.formatTable(L.parseDraft("/hf/my-drafter")), "/hf/my-drafter");
  const which = file => L.nameParts(`https://huggingface.co/a/b/blob/main/${file}`, true).which;
  assert.equal(which("UD-Q6_K/Qwen4-35B-A3B-UD-Q6_K-00002-of-00002.gguf"), "UD-Q6_K");
  assert.equal(which("Qwen4-35B-A3B-PLE-Q8_0.gguf"), "Q8_0");
  assert.equal(which("Qwen4-35B-A3B-UD-Q4_K_XL.gguf"), "UD-Q4_K_XL");
});

test("what the folder lacks", () => {
  assert.equal(L.missing({bytes: 5, ready: 1}), "download");  // (the same run prepares the rest)
  assert.equal(L.missing({bytes: 0, ready: 1}), "prepare");
  for (const f of [null, {loading: true}, {error: "x"}, {bytes: 0, ready: 0}]) assert.equal(L.missing(f), null);
  const plan = {problem: "no table"};
  assert.equal(L.unusable({bytes: 0, ready: 0}, plan), "no table");
  for (const f of [null, {loading: true}, {error: "x"}, {bytes: 1}, {bytes: 0, ready: 1}]) assert.equal(L.unusable(f, plan), null);
  for (const q of [null, {loading: true}, {problem: null}]) assert.equal(L.unusable({bytes: 0, ready: 0}, q), null);
});

// actions.js with the configurator's answers made up here (fetch), and no page.
const answers = {};
globalThis.location ??= {hash: "#t=x", search: "", pathname: "/"};
globalThis.history ??= {replaceState() {}};
globalThis.document ??= {createTreeWalker: () => ({}), createComment: () => ({}), createElement: () => ({})};
globalThis.fetch = async path => {
  const a = answers[path.split("?")[0]], body = await (a ? a() : {});
  return {ok: true, status: 200, json: async () => body, text: async () => JSON.stringify(body)};
};
const {S} = await import("../ui/configurator/store.js");
const A = await import("../ui/configurator/actions.js");
const sleep = ms => new Promise(r => setTimeout(r, ms));

test("a change waits for its own file check", async () => {
  let n = 0, late;
  answers["/api/files"] = () => (++n === 1 ? new Promise(r => { late = r; }) : {bytes: 7, ready: 0});
  Object.assign(S, {family: "q", profile: "p", folder: "/f", settings: {rows: [], values: {"model.weights": "w"}}, values: {}, files: {bytes: 0, ready: 0}});
  A.setValue("model.vision", "host");
  assert.ok(S.files.loading);  // (at once: Apply cannot go on with what the settings before needed)
  await sleep(400);
  A.setValue("model.vision", "off");
  late({bytes: 0, ready: 0});
  await sleep(50);
  assert.ok(S.files.loading);  // (the answer for the settings before)
  await sleep(400);
  assert.equal(S.files.bytes, 7);
});

test("a download that starts while the list is read is followed to its end", async () => {
  let first, reads = 0;
  answers["/api/download"] = () => ({id: "b"});
  answers["/api/downloads"] = () => (++reads === 1 ? new Promise(r => { first = r; }) : {downloads: [{id: "b", state: "done"}]});
  S.folder = null;
  A.pollDownloads();
  await sleep(10);
  const id = await A.startDownload("b", "p", {});
  first({downloads: []});  // (the list from before it)
  assert.equal((await A.finished(id)).state, "done");
});
