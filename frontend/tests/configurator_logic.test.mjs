// The configurator page's settings logic (frontend/ui/configurator/logic.js): node --test (test_configurator.py).
import {test} from "node:test";
import assert from "node:assert/strict";
import * as L from "../ui/configurator/logic.js";

const qwen4 = {max_tokens: 1048576, vram_max_tokens: 262144, max_seqs: [1, 8], host_ram: true, checkpoints: [{weights: "w"}]};
const qwen27 = {max_tokens: 262144, max_seqs: [1, 8], quality_mode: true, checkpoints: [{weights: "a"}, {weights: "b", default: true}]};

test("the default checkpoint", () => {
  assert.equal(L.defaultCheckpoint(qwen27).weights, "b");
  assert.equal(L.defaultCheckpoint(qwen4).weights, "w");
});

test("choices", () => {
  assert.deepEqual(L.contextChoices(qwen4), [32768, 131072, 262144, 1048576]);
  assert.deepEqual(L.contextChoices(qwen27), [32768, 131072, 262144]);
  assert.deepEqual(L.seqChoices(qwen4), [1, 2, 4, 8]);
});

test("what you want, both ways", () => {
  const w = L.want(qwen4, {}, {"engine.max_tokens": 262144, "engine.max_seqs": 4, "model.vision": null});
  assert.deepEqual(w, {ctx: 262144, seqs: 4, images: true, quality: false});
  const big = L.wantValues(qwen4, {...w, ctx: 1048576});
  assert.equal(big["engine.kv_ram_gib"], 12);
  assert.equal(big["engine.experts_ram_gib"], 3);
  assert.equal(L.wantValues(qwen4, w)["engine.kv_ram_gib"], null);
  assert.equal(L.wantValues(qwen27, {...w, images: false, quality: true})["model.vision"], "off");
  assert.equal(L.wantValues(qwen27, {...w, quality: true})["engine.act_a4x2"], "all");
  assert.ok(!("engine.act_a4x2" in L.wantValues(qwen4, w)));
  // a change not saved yet wins over the saved value
  assert.equal(L.want(qwen4, {"engine.max_seqs": 2}, {"engine.max_seqs": 4}).seqs, 2);
  assert.equal(L.want(qwen27, {}, {"engine.act_a4x2": "off"}).quality, false);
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

test("a value set by hand shows as Custom and stays when another choice changes", () => {
  const saved = {"engine.max_tokens": 100000, "engine.max_seqs": 3, "engine.act_a4x2": "decode"};
  const w = L.want(qwen27, {}, saved);
  assert.deepEqual(w, {ctx: 100000, seqs: 3, images: true, quality: "decode"});
  assert.deepEqual(L.withCustom([1, 2], 3, String).at(-1), {value: 3, label: "Custom: 3", custom: true});
  assert.equal(L.withCustom([1, 2], 2, String).length, 2);
  assert.deepEqual(L.wantChange(qwen27, w, "images", false), {"model.vision": "off"});
  assert.deepEqual(L.wantChange(qwen27, w, "quality", true), {"engine.act_a4x2": "all"});
  assert.equal(L.wantValues(qwen27, w)["engine.act_a4x2"], "decode");
});
