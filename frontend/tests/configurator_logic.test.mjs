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
});

test("repositories and GGUF names", () => {
  assert.equal(L.repoOf("https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/tree/main"), "unsloth/Qwen3.8-27B-GGUF");
  assert.equal(L.repoOf(" hf.co/a/b/ ".replace("hf.co", "https://hf.co")), "a/b");
  assert.equal(L.repoOf("owner/name"), "owner/name");
  assert.ok(L.isGguf("unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_XL"));
  assert.ok(!L.isGguf("gdnfp4"));
});

test("the API name and the checkpoint a first run starts with", () => {
  const rows = [{key: "model.served_model_name", default: "nemochonk-nano-95b-a7b"}];
  assert.equal(L.apiName({}, {values: {}, rows}), "nemochonk-nano-95b-a7b");
  assert.equal(L.apiName({}, {values: {"model.served_model_name": "mine"}, rows}), "mine");
  assert.equal(L.apiName({}, null), "qjet");
  const c = (weights, ok, more) => ({weights, fit: ok == null ? null : {ok}, ...more});
  const start = checkpoints => L.startCheckpoint({checkpoints}).weights;
  assert.equal(start([c("a", null, {default: true}), c("b")]), "a");
  assert.equal(start([c("a", false, {default: true}), c("b", true), c("d", true, {present: true})]), "d");
  assert.equal(start([c("a", false, {default: true}), c("b", false)]), "a");
  assert.deepEqual(L.sizeRange([{checkpoints: [c("a", null, {size_gb: 17.4})]}, {checkpoints: [c("b", null, {size_gb: 63.3})]}]), [17, 64]);
  assert.equal(L.sizeRange(null), null);
});
