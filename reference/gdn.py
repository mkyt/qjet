"""The gated delta rule of the hybrid models' linear attention layers (Qwen3.8, Qwen4, NemoChonk): its definition and the
chunk-parallel form that the engine computes."""

import torch


def l2norm(x, eps=1e-6):
    return x * torch.rsqrt((x * x).sum(-1, keepdim=True) + eps)


def gated_delta_recurrent(q, k, v, g, beta, state):
    """Token-by-token gated delta rule (the definition).

    q, k: [T, H, dk] (already l2-normalized, q scaled); v: [T, H, dv]; g, beta: [T, H]; state: [H, dk, dv] fp32.
    Returns (o [T, H, dv], new state).
    """
    S = state.clone()
    out = torch.empty_like(v)
    for t in range(q.shape[0]):
        S = S * g[t].exp()[:, None, None]
        kv_mem = torch.einsum("hkv,hk->hv", S, k[t])
        delta = (v[t] - kv_mem) * beta[t][:, None]
        S = S + torch.einsum("hk,hv->hkv", k[t], delta)
        out[t] = torch.einsum("hkv,hk->hv", S, q[t])
    return out, S


def gated_delta_chunked(q, k, v, g, beta, state, chunk=64):
    """Chunk-parallel gated delta rule (WY / UT form), identical in exact arithmetic to the recurrent one.

    Within a chunk of length C, with cumulative log-decay c_i and D_ij = exp(c_i - c_j) for j <= i:
      A = I + tril(diag(beta) K K^T * D, -1)          (unit lower triangular)
      U = A^-1 diag(beta) V,   W = A^-1 diag(beta) (K * exp(c))
      V' = U - W S0
      O  = (Q * exp(c)) S0 + tril(Q K^T * D) V'
      S1 = exp(c_C) S0 + (K * exp(c_C - c))^T V'
    """
    T, H, dk = k.shape
    out = torch.empty_like(v)
    S = state.clone()
    for s in range(0, T, chunk):
        e = min(s + chunk, T)
        qc, kc, vc = q[s:e].transpose(0, 1), k[s:e].transpose(0, 1), v[s:e].transpose(0, 1)  # [H, C, d]
        gc, bc = g[s:e].transpose(0, 1), beta[s:e].transpose(0, 1)  # [H, C]
        C = e - s
        c = gc.cumsum(-1)
        D = (c[:, :, None] - c[:, None, :])
        causal = torch.ones(C, C, dtype=torch.bool, device=q.device).tril()
        D = torch.where(causal, D, torch.full_like(D, float("-inf"))).exp()  # [H, C, C]
        kb = kc * bc[..., None]
        A = (kb @ kc.transpose(-1, -2)) * D
        A = torch.eye(C, device=q.device) + A.tril(-1)
        U = torch.linalg.solve_triangular(A, vc * bc[..., None], upper=False, unitriangular=True)
        W = torch.linalg.solve_triangular(A, kb * c.exp()[..., None], upper=False, unitriangular=True)
        Vn = U - W @ S
        o = (qc * c.exp()[..., None]) @ S + ((qc @ kc.transpose(-1, -2)) * D) @ Vn
        out[s:e] = o.transpose(0, 1)
        last = c[:, -1:]
        S = S * last.exp()[..., None] + (kc * (last - c).exp()[..., None]).transpose(-1, -2) @ Vn
    return out, S
