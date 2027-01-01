"""Top-k / log-softmax and the sampler."""

import random

import torch

from q27lib import call

dev = "cuda"
V = 248320


def sample(logits, temperature, top_k, top_p, u, out, min_p=0.0, counts=None, presence=0.0, frequency=0.0):
    """u: the rows' draw keys (int64; the same key draws the same token from the same distribution)."""
    call("q27t_sample", logits, logits.shape[0], V, temperature, top_k, top_p, u, out, min_p,
         0 if counts is None else counts, presence, frequency)


def keys(n, seed=1):
    rng = random.Random(seed)
    return [rng.getrandbits(63) for _ in range(n)]


def test_logsoftmax_topk():
    T, k = 5, 20
    logits = torch.randn(T, V, device=dev) * 4
    logits[1, 100:110] = 30.0  # ties: lower index first
    ids, logp = torch.empty(T, k, dtype=torch.int32, device=dev), torch.empty(T, k, device=dev)
    call("q27t_logsoftmax_topk", logits, T, V, k, ids, logp)
    lp = torch.log_softmax(logits.double(), -1)
    ref_v, ref_i = lp.topk(k, -1)
    torch.testing.assert_close(logp.double(), ref_v, rtol=0, atol=1e-5)
    assert torch.equal(ids[1, :10].cpu(), torch.arange(100, 110, dtype=torch.int32))
    assert torch.equal(ids[[0, 2, 3, 4]].long(), ref_i[[0, 2, 3, 4]])


def test_sample_greedy_and_distribution():
    logits = torch.full((1, V), -30.0, device=dev)
    logits[0, [5, 7, 9]] = torch.tensor([2.0, 1.0, 0.0], device=dev)
    out = torch.empty(1, dtype=torch.int32, device=dev)
    u = torch.zeros(1, dtype=torch.int64, device=dev)
    sample(logits, 0.0, 20, 1.0, u, out)
    assert out.item() == 5
    # temperature 1, top_k 20, top_p 1: frequencies follow softmax over {5, 7, 9}.
    counts = {5: 0, 7: 0, 9: 0}
    n = 3000
    for x in keys(n):
        u.fill_(x)
        sample(logits, 1.0, 20, 1.0, u, out)
        counts[out.item()] += 1
    p = torch.softmax(torch.tensor([2.0, 1.0, 0.0]), 0)
    for (tok, c), pt in zip(counts.items(), p.tolist()):
        assert abs(c / n - pt) < 0.03, (tok, c / n, pt)
    # top_p 0.5 keeps only the most likely token (p = 0.665).
    for x in keys(50):
        u.fill_(x)
        sample(logits, 1.0, 20, 0.5, u, out)
        assert out.item() == 5


def test_sample_topk_matches_full_sort():
    """The two-stage top-k against torch over a row with ties and segment-boundary candidates."""
    logits = torch.randn(1, V, device=dev)  # max ~5 over 248K samples
    logits[0, 2040:2056] = 12.0  # ties across the first segment boundary
    logits[0, V - 5:] = 11.0     # the partial last segment
    out = torch.empty(1, dtype=torch.int32, device=dev)
    u = torch.zeros(1, dtype=torch.int64, device=dev)
    sample(logits, 0.0, 20, 1.0, u, out)
    assert out.item() == 2040
    # With temperature 1e-3 and top_k 64 the pick among the 16 tied tokens follows the key.
    picks = []
    for x in keys(64):
        u.fill_(x)
        sample(logits, 1e-3, 64, 1.0, u, out)
        picks.append(out.item())
    assert set(picks) <= set(range(2040, 2056)) and len(set(picks)) >= 12


def test_sample_min_p():
    logits = torch.full((1, V), -30.0, device=dev)
    logits[0, [5, 7, 9]] = torch.tensor([2.0, 1.0, 0.0], device=dev)  # p / p_max = 1, 0.37, 0.14
    out = torch.empty(1, dtype=torch.int32, device=dev)
    u = torch.zeros(1, dtype=torch.int64, device=dev)
    seen = set()
    for x in keys(100):
        u.fill_(x)
        sample(logits, 1.0, 20, 1.0, u, out, min_p=0.2)
        seen.add(out.item())
    assert seen == {5, 7}
    # Within what min_p keeps, the frequencies follow softmax over {5, 7}.
    n, hits = 2000, 0
    for x in keys(n):
        u.fill_(x)
        sample(logits, 1.0, 20, 1.0, u, out, min_p=0.2)
        hits += out.item() == 5
    assert abs(hits / n - 1 / (1 + torch.e ** -1)) < 0.03


def test_sample_penalties():
    """OpenAI's presence / frequency penalties on the logits, the top k taken after them, and the count kept."""
    logits = torch.randn(1, V, device=dev)
    top = torch.arange(100, 164, device=dev)
    logits[0, top] = torch.linspace(20.0, 10.0, 64, device=dev)  # the 64 highest
    counts = torch.zeros(V, dtype=torch.int32, device=dev)
    counts[100], counts[101], counts[102] = 1, 3, 2
    out = torch.empty(1, dtype=torch.int32, device=dev)
    u = torch.zeros(1, dtype=torch.int64, device=dev)
    pres, freq = 1.5, 0.75
    pen = logits[0].double().clone()
    c = counts.double()
    pen -= pres * (c > 0) + freq * c
    ref = pen[top].sort(descending=True)
    # greedy: the best after the penalties (and the token counted)
    sample(logits, 0.0, 20, 1.0, u, out, counts=counts, presence=pres, frequency=freq)
    assert out.item() == top[ref.indices[0]].item()
    assert counts[out.item()].item() == 1
    counts[out.item()] = 0
    # top_k 4 after the penalties, temperature 1: the frequencies follow softmax over those 4.
    keep = top[ref.indices[:4]].tolist()
    p = torch.softmax(ref.values[:4], 0).tolist()
    n, seen = 3000, {t: 0 for t in keep}
    for x in keys(n):
        u.fill_(x)
        sample(logits, 1.0, 4, 1.0, u, out, counts=counts, presence=pres, frequency=freq)
        t = out.item()
        assert t in seen, t
        seen[t] += 1
        counts[t] -= 1  # (undo the count)
    for t, pt in zip(keep, p):
        assert abs(seen[t] / n - pt) < 0.03, (t, seen[t] / n, pt)
    assert counts[100].item() == 1 and counts[101].item() == 3 and counts[102].item() == 2


def test_sample_same_key_same_token():
    """A key draws the same token from the same distribution, and changing the other logits outside the kept set or
    reordering nothing else does not change it; different keys spread over the distribution."""
    logits = torch.full((2, V), -30.0, device=dev)
    logits[:, [5, 7, 9, 11]] = torch.tensor([2.0, 1.5, 1.0, 0.5], device=dev)
    logits[1, 1000] = -20.0  # (outside top_k 4 in both rows)
    out = torch.empty(2, dtype=torch.int32, device=dev)
    u = torch.zeros(2, dtype=torch.int64, device=dev)
    for x in keys(200, 3):
        u.fill_(x)
        sample(logits, 1.0, 4, 1.0, u, out)
        assert out[0].item() == out[1].item()


M64 = (1 << 64) - 1


def sample_key(seed, pos):
    """spec.h's sample_key (as a signed int64)."""
    z = (seed + (pos * 8 + 1) * 0x9E3779B97F4A7C15) & M64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & M64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & M64
    z ^= z >> 31
    return z - (1 << 64) if z >> 63 else z


def top64(logits):
    v, i = torch.empty(len(logits), 64, device=dev), torch.empty(len(logits), 64, dtype=torch.int32, device=dev)
    for a in range(0, len(logits), 8):
        call("q27t_topk_rows", logits[a:a + 8].contiguous(), len(logits[a:a + 8]), V, 64, v[a:], i[a:])
    return v, i


def i32(x):
    return torch.tensor(x, dtype=torch.int32, device=dev)


def test_chain_accept_is_the_plain_draw():
    """Each token of a chain's accept step is sample()'s at its key, whatever was drafted, and the first draft that is not
    ends it; alone and as lanes of a batched step."""
    torch.manual_seed(7)
    D, seed, pos = 5, 1234567, 900
    logits = torch.randn(D + 1, V, device=dev) * 3
    v, i = top64(logits)
    for temp in (0.8, 0.0):
        want = torch.empty(D + 1, dtype=torch.int32, device=dev)
        k = torch.tensor([sample_key(seed, pos + r) for r in range(D + 1)], device=dev)
        sample(logits, temp, 20, 0.95, k, want, min_p=0.02)
        want = want.tolist()
        r0, Ds, ids, rows = [], [], [], []
        for good in range(D + 1):  # (the first `good` drafts are the target's)
            chain = [3] + want[:good] + [(t + 1) % V for t in want[good:D]]
            out = torch.zeros(33, dtype=torch.int32, device=dev)
            call("q27t_chain_accept", v, i, 20 if temp else 1, i32(chain), D, temp, 0.95, 0.02, seed, pos, out, 0, 0.0, 0.0)
            assert out[: good + 2].tolist() == [good + 1] + want[: good + 1]
            r0.append(len(ids)), Ds.append(D), rows.append(torch.arange(D + 1, device=dev))
            ids += chain
        n, r = len(r0), torch.cat(rows)
        out = torch.zeros(n, 33, dtype=torch.int32, device=dev)
        want = torch.empty(D + 1, dtype=torch.int32, device=dev)
        sample(logits, temp, 20, 0.95, k, want)  # (the lanes here: no min_p)
        arr = [torch.tensor(x, dtype=t) for x, t in ((r0, torch.int32), (Ds, torch.int32), ([seed] * n, torch.int64),
                                                     ([pos] * n, torch.int64))]
        call("q27t_chain_accept_lanes", v[r].contiguous(), i[r].contiguous(), 20 if temp else 1, i32(ids), n, arr[0],
             arr[1], temp, 0.95, arr[2], arr[3], out, 33)
        for z, got in enumerate(out.tolist()):
            m, w = got[0], want.tolist()
            d = ids[r0[z] + 1 : r0[z] + 1 + D]
            assert m == next((j for j in range(D) if d[j] != w[j]), D) + 1 and got[1 : m + 1] == w[:m]


def test_chain_accept_penalties():
    """A chain's row counts the drafts before it; the step's tokens are counted after it."""
    torch.manual_seed(8)
    D, seed, pos, pres, freq = 4, 99, 50, 0.7, 0.4
    logits = torch.randn(1, V, device=dev).repeat(D + 1, 1) * 2  # (the same row: a token taken is penalized in the next)
    counts = torch.zeros(V, dtype=torch.int32, device=dev)
    best = logits[0].topk(8).indices
    counts[best[1]] = 2
    start = counts.clone()
    want = []
    for r in range(D + 1):  # one token at a time
        out = torch.empty(1, dtype=torch.int32, device=dev)
        sample(logits[r : r + 1], 0.8, 20, 1.0, torch.tensor([sample_key(seed, pos + r)], device=dev), out, counts=counts,
               presence=pres, frequency=freq)
        want.append(out.item())
    v, i = top64(logits)
    got, c = torch.zeros(33, dtype=torch.int32, device=dev), start.clone()
    call("q27t_chain_accept", v, i, 20, i32([best[1].item()] + want[:D]), D, 0.8, 1.0, 0.0, seed, pos, got, c, pres, freq)
    assert got[: D + 2].tolist() == [D + 1] + want
    assert torch.equal(c, counts)
