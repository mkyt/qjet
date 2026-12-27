"""How often the model uses each routed expert of NemoChonk Nano 95B A7B, for where the engine puts them at the start
(engine/src/models/nemochonk/expert_uses.inc): the mean over answers to the prompts below, each counted alike.

    docker compose --profile dev run --rm dev python scripts/nemochonk_expert_uses.py --model <directory or GGUF>

--check: the uses of the prompts' second half that the experts used most in the first half's cover, at the share of
experts VRAM holds.
"""

import argparse
import ctypes
import os
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "engine/python"), str(ROOT / "reference")]
os.environ.setdefault("MAX_SEQS", "1")
os.environ.setdefault("VISION", "off")
EOS = 2
THINK, SAY = "high", "none"  # reasoning_effort
PROMPTS = [
    (THINK, "Prove that the square root of 3 is irrational, then generalize the result."),
    (SAY, "東京から京都まで旅行する二泊三日の計画を立ててください。予算は一人五万円です。"),
    (SAY, "Write a TypeScript function that debounces another function, with unit tests in Vitest."),
    (THINK, "A train leaves at 9:40 and covers 212 km at 88 km/h. When does it arrive if it stops twice for 6 minutes?"),
    (SAY, "Summarize the causes of the fall of the Western Roman Empire in five paragraphs."),
    (SAY, "次の文章を敬語に直してください。「明日の会議、出られないから資料だけ送っといて。」その理由も説明してください。"),
    (SAY, "Produce a JSON array of 25 fictional employees with id, name, department, salary and start_date."),
    (SAY, "Écris une courte histoire sur un phare abandonné en Bretagne."),
    (THINK, "Pythonでダイクストラ法を実装し、計算量を説明してください。"),
    (SAY, "Write a SQL schema for a library with books, members and loans, then five useful queries."),
    (SAY, "Erkläre den Unterschied zwischen TCP und UDP mit Beispielen aus der Praxis."),
    (SAY, "Give me a recipe for vegetable curry for six people, with a shopping list."),
    (THINK, "Design a rate limiter for a public API that serves 50k requests per second. Discuss trade-offs."),
    (SAY, "夏目漱石の「こころ」のあらすじと主題を、高校生向けに解説してください。"),
    (SAY, "Write a bash script that backs up a directory to a remote host with rsync and rotates seven copies."),
    (SAY, "Compare mRNA vaccines with viral vector vaccines for a general audience."),
    (SAY, "用中文介绍一下长江三峡的地理和历史。"),
    (THINK, "Find all integer solutions of x^2 - 5y^2 = 4 and explain the method."),
    (SAY, "Write an HTML page with CSS for a photographer's portfolio with a grid of images."),
    (SAY, "Draft a polite e-mail to a landlord asking to repair a broken heater before winter."),
    (SAY, "Rustで所有権と借用を説明し、簡単なリンクリストの例を書いてください。"),
    (SAY, "Continue this story: The last lighthouse keeper heard a knock at three in the morning."),
    (SAY, "Convert this list to a Markdown table with columns country, capital, population: France, Japan, Brazil, Kenya, Canada, Vietnam, Norway, Peru."),
    (THINK, "Explain how garbage collection works in the JVM and how to tune G1."),
    (THINK, "Three people split a bill of 187.40 euros in the ratio 2:3:5. How much does each pay? Check the result."),
    (SAY, "日本酒の種類と、それぞれに合う料理を教えてください。"),
    (SAY, "Write a Go program that serves files over HTTP with request logging and graceful shutdown."),
    (SAY, "Explica las diferencias entre el arte barroco y el renacentista."),
    (THINK, "Is it better to rent or to buy a home? Work through an example with numbers over ten years."),
    (SAY, "議事録のテンプレートを作り、架空の会議で埋めてください。"),
    (SAY, "Write a YAML file for a CI pipeline that lints, tests and publishes a Python package."),
    (SAY, "Explain photosynthesis to a ten-year-old, then to a biology student."),
    (SAY, "List twenty English idioms with their meanings and an example sentence each."),
    (THINK, "C++でスレッドプールを実装し、設計の要点を説明してください。"),
    (SAY, "한국의 전통 음식 다섯 가지를 소개해 주세요."),
    (SAY, "Write a cover letter for a junior data analyst who is changing careers from teaching."),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--n", type=int, default=500, help="tokens an answer")
    ap.add_argument("--check", action="store_true", help="print the coverage, write nothing")
    ap.add_argument("--out", default=str(ROOT / "engine/src/models/nemochonk/expert_uses.inc"))
    args = ap.parse_args()

    from q27lib import Engine, lib
    from qwen27b.paths import engine_target
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(engine_target("nemochonk") / "tokenizer.json"))
    eng, L = Engine(args.model, max_tokens=8192, prefill_chunk=1024), lib()
    L.nct_expert_uses.argtypes, L.nct_expert_uses.restype = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64], ctypes.c_int64
    size = L.nct_expert_uses(eng.h, None, 0)
    if not size:
        sys.exit("the engine counts uses only with experts in both memories (NEMOCHONK_CPU_EXPERTS)")

    def uses():
        a = np.zeros(size, np.uint64)
        L.nct_expert_uses(eng.h, a.ctypes.data, size)
        return a.astype(np.float64)

    rows, before = [], uses()
    for i, (effort, text) in enumerate(PROMPTS):
        ids = tok.encode(f'<s>[MODEL_SETTINGS]{{"reasoning_effort": "{effort}"}}[/MODEL_SETTINGS][INST]{text}[/INST]').ids
        eng.reset()
        out = [eng.spec_begin(ids, max_new=args.n, temperature=0.7, min_p=0.02, seed=i)]
        while len(out) < args.n and EOS not in out[-4:]:
            out += eng.spec_step()
        now = uses()
        rows.append((now - before).reshape(-1, 512))
        before = now
        print(f"{i + 1}/{len(PROMPTS)}: {len(out)} tokens", flush=True)
    f = np.stack([r / np.maximum(r.sum(1, keepdims=True), 1) for r in rows])  # [answers][layers][512] shares of a layer's
    if args.check:
        half = len(rows) // 2
        top = np.argsort(-f[:half].mean(0), axis=1)[:, :250]
        cover = np.take_along_axis(f[half:], np.broadcast_to(top, (len(rows) - half, *top.shape)), 2).sum(2).mean(1)
        print("250 of 512 experts cover", " ".join(f"{x:.2f}" for x in cover), f"(mean {cover.mean():.3f}; unordered: 0.49)")
        return
    # uses a token (10 a layer) as 255 sqrt(u), at most 1
    q = np.rint(255 * np.sqrt(np.minimum(10 * f.mean(0), 1))).astype(int)
    lines = [f"// scripts/nemochonk_expert_uses.py: [{q.shape[0]} layers with experts][512], 255 sqrt(uses a token)"]
    for layer in q:
        lines += [",".join(map(str, layer[i:i + 32])) + "," for i in range(0, 512, 32)]
    pathlib.Path(args.out).write_text("\n".join(lines) + "\n")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
