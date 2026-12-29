"""The directions a drafter's output rows vary in (docs/architecture.md, "The drafter's candidates"): the engine ranks the
vocabulary for the drafter with the target's head projected on them, and multiplies only the best few hundred ids by the
head itself (engine/src/drafter/draft_head.cu).

    # the drafter's rows on the prompts of tools/draft_vocab.py and in more languages (GPU, about 3 minutes), then the basis
    docker compose --profile dev run --rm -e QJET_LIB=/build/engine/libglimmer.so dev \\
        python tools/draft_basis.py --out bench/draft-vocab/glimmer-basis-512.bin

The basis: the first --rank eigenvectors of the rows' second moments, turned by a random rotation (every direction then
carries about the same share, which NVFP4's blocks of 16 want), as int8 with a scale a row. A share of the tasks is left out
and reported on: how much of their rows' energy the basis holds and, with the target's head, how many of the true top 16
ids are among the best 256 / 512 / 1,024 of the projection.

File: "QJDB", version 1, rank, hidden size (int32 each), int8 [rank][hidden], float32 [rank].
"""

import argparse
import ctypes
import json
import pathlib
import random
import struct
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "engine/python"), str(ROOT / "reference"), str(ROOT / "tools")]
from draft_vocab import load_tasks, model_paths  # noqa: E402

MORE = [
    "请详细介绍唐朝的历史、文化和著名诗人。", "用中文解释什么是区块链,并举例说明它的应用。", "写一篇关于春天的短文。",
    "한국의 전통 음식과 그 역사에 대해 설명해 주세요.", "파이썬으로 간단한 할 일 관리 프로그램을 작성해 주세요.",
    "Explique les causes de la Révolution française et ses conséquences.", "Écris une recette détaillée de la ratatouille.",
    "Erkläre den Unterschied zwischen Kernfusion und Kernspaltung.", "Schreibe eine kurze Geschichte über einen Bergführer in Tirol.",
    "Explica cómo funciona el sistema inmunitario humano.", "Escribe un plan de viaje de cinco días por Andalucía.",
    "Объясни, как работает двигатель внутреннего сгорания.", "Расскажи о жизни и творчестве Антона Чехова.",
    "Descreva a história do Brasil desde a independência.", "Spiega le differenze tra Rinascimento e Barocco.",
    "اشرح أهمية الماء في حياة الإنسان والبيئة.", "भारत के प्रमुख त्योहारों के बारे में विस्तार से बताइए।",
    "Giải thích biến đổi khí hậu và các giải pháp.", "Jelaskan sejarah kemerdekaan Indonesia.", "Opisz historię Warszawy.",
    "Write a JSON list of 30 fictional employees from Iceland, Hungary, Ghana and Vietnam: name, town, employer, hobby.",
    "List 40 chemical elements in a Markdown table: symbol, atomic number, discoverer, year.",
    "Write a legal contract for renting a flat, with numbered clauses.", "Write a clinical summary of type 2 diabetes treatment.",
    "Write LaTeX for a one-page proof that the square root of 2 is irrational.", "Write a CSS and HTML landing page for a bakery.",
    "Write a Kotlin Android view model with coroutines.", "Write a Terraform module for an S3 bucket with versioning.",
    "Write a sonnet about the sea, then a haiku, then a limerick.", "Translate into French, German and Spanish: 'The early bird catches the worm.'",
]


def collect(args, tasks):
    """The rows [n][hidden] (BF16, CPU) of the drafted positions, and each row's task."""
    import torch
    from transformers import AutoTokenizer

    import q27lib

    target, drafter = model_paths(args.model)
    tok = AutoTokenizer.from_pretrained(target)
    eng = q27lib.Engine(target, max_tokens=8192, draft=drafter)
    lib = q27lib.lib()
    hidden = json.loads((pathlib.Path(target) / "config.json").read_text())
    hidden = hidden.get("text_config", hidden)["hidden_size"]
    block = json.loads((pathlib.Path(drafter) / "config.json").read_text())["dflash_config"]["block_size"]
    eos = json.loads((pathlib.Path(target) / "generation_config.json").read_text())["eos_token_id"]
    rows, owner, buf, t0 = [], [], torch.empty((block, hidden), dtype=torch.bfloat16), time.perf_counter()
    for i, (text, thinking) in enumerate(tasks):
        kw = {"reasoning_effort": "high" if thinking else "low"} if args.model == "glimmer" else {"enable_thinking": thinking}
        ids = tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True, **kw)
        ids = list(ids["input_ids"]) if not isinstance(ids, list) else ids
        eng.reset()
        out = [eng.spec_begin(ids, 1.0, 20, 0.95, seed=i)]
        while len(out) < args.max_new and out[-1] not in eos:
            out += eng.spec_step()
            if lib.q27_debug_draft_hidden(eng.h, ctypes.c_void_p(buf.data_ptr())):
                raise RuntimeError(lib.q27_last_error())
            rows.append(buf[1:].clone())
            owner += [i] * (block - 1)
        if (i + 1) % 40 == 0:
            print(f"{i + 1}/{len(tasks)} tasks, {len(owner)} rows, {time.perf_counter() - t0:.0f} s", flush=True)
    eng.close()
    return torch.cat(rows), torch.tensor(owner)


def head_rows(target, device):
    """The target's NVFP4 lm_head as FP16 rows (without the global scale)."""
    import torch
    from safetensors import safe_open

    index = json.loads((pathlib.Path(target) / "model.safetensors.index.json").read_text())["weight_map"]

    def get(name):
        with safe_open(pathlib.Path(target) / index[name], "pt") as f:
            return f.get_tensor(name).to(device)

    w, sf = get("lm_head.weight"), get("lm_head.weight_scale").float()
    table = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, 0, -.5, -1, -1.5, -2, -3, -4, -6], device=device)
    out = torch.empty(w.shape[0], w.shape[1] * 2, dtype=torch.float16, device=device)
    for i in range(0, w.shape[0], 8192):
        b = w[i:i + 8192]
        out[i:i + 8192] = table[torch.stack([b & 15, b >> 4], -1).flatten(1).long()] * sf[i:i + 8192].repeat_interleave(16, 1)
    return out


def main():
    import torch

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="glimmer", choices=("glimmer",))
    ap.add_argument("--rank", type=int, default=512, help="directions (a multiple of 128)")
    ap.add_argument("--max-new", type=int, default=400, help="tokens generated a task")
    ap.add_argument("--rows", help="keep the rows in this file, or read them from it when it exists")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    tasks = load_tasks(random.Random(0)) + [(p, False) for p in MORE]
    if args.rows and pathlib.Path(args.rows).exists():
        H, owner = torch.load(args.rows)
    else:
        H, owner = collect(args, tasks)
        if args.rows:
            torch.save((H, owner), args.rows)
    G = "cuda"
    held = owner % 10 == 7
    K = H.shape[1]

    def basis(sel):
        C, X = torch.zeros(K, K, device=G), H[sel]
        for part in X.split(16384):
            x = part.to(G).float()
            x /= x.norm(dim=1, keepdim=True)
            C += x.T @ x
        V = torch.linalg.eigh(C)[1].flip(1)[:, :args.rank]
        R = torch.linalg.qr(torch.randn(args.rank, args.rank, generator=torch.Generator().manual_seed(0)))[0].to(G)
        B = (V @ R).T
        scale = B.abs().amax(1) / 127
        return (B / scale[:, None]).round().to(torch.int8), scale

    q, scale = basis(~held)
    B, X = q.float() * scale[:, None], H[held][::7].to(G).float()
    print(f"{len(H)} rows of {len(tasks)} tasks; on {int(held.sum())} rows of {int(owner[held].unique().numel())} tasks left out:")
    print(f"  energy in the basis {((X @ B.T).square().sum(1) / X.square().sum(1)).mean():.4f}")
    W = head_rows(model_paths(args.model)[0], G)
    W = W[:len(W) // 128 * 128]
    P = torch.cat([w.float() @ B.T for w in W.split(16384)])
    hits, n = dict.fromkeys((128, 256, 512, 1024), 0), 0
    for x in X.split(512):
        true = torch.cat([x @ w.float().T for w in W.split(16384)], 1).topk(16, 1).indices
        s = (x @ B.T) @ P.T
        rank = torch.stack(
            [(s > s.gather(1, true[:, j:j + 1])).sum(1) for j in range(16)], 1)
        n += len(x)
        for c in hits:
            hits[c] += (rank < c).float().mean(1).sum().item()
    print("  true top 16 among the projection's best " + ", ".join(f"{c}: {v / n:.4f}" for c, v in hits.items()))
    q, scale = basis(torch.ones_like(held))  # (the file: from every task)
    with open(args.out, "wb") as f:
        f.write(b"QJDB" + struct.pack("<3i", 1, args.rank, K) + q.cpu().numpy().tobytes() + scale.cpu().numpy().astype("<f4").tobytes())
    print(f"wrote {args.out} ({pathlib.Path(args.out).stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
