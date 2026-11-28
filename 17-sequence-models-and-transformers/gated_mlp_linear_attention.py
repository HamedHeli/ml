"""Numerical checks for the gated-MLP and linear-attention Q&A (see gated-mlp-linear-attention-qa.md).

NumPy only, under a second (the figure needs matplotlib and is only drawn with --plot). One function per question:

    silu_table              SiLU = z * sigmoid(z): its minimum, and the "scaling" example h_j = SiLU(g_j) * u_j
    linear_vs_softmax       causal softmax attention vs linear attention: the parallel form equals the recurrent form
    attention_costs         multiply-adds for softmax O(n^2 d) vs linear O(n d^2), and the crossover n = d
    linear_state_sizes      a Llama-3-8B-shaped model with linear attention: 8 states of 128 x 128 per layer vs KV cache
    kv_cache_reads          bytes read per generated token at 120K context, and the bandwidth limit that follows
    dilution                weight on one relevant row among n: softmax (exponential in the score gap) vs linear
    per_position_weights    what Llama 3 8B would cost if W_Q, W_K, W_V were different at every position

Run:  python 17-sequence-models-and-transformers/gated_mlp_linear_attention.py [--plot]
"""

from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def silu(z):
    return z * sigmoid(z)


def elu_plus_one(z):
    return np.where(z > 0, z + 1.0, np.exp(np.minimum(z, 0.0)))   # ELU(z) + 1 > 0 for every z


def softmax(s, axis=-1):
    s = s - s.max(axis=axis, keepdims=True)
    e = np.exp(s)
    return e / e.sum(axis=axis, keepdims=True)


# --------------------------------------------------------------------------------------------------- Q2: SiLU

def silu_table(u=2.0, gate_inputs=(-4.0, 0.0, 1.0, 3.0)):
    z = np.linspace(-6, 0, 600001)
    i = int(np.argmin(silu(z)))
    return {
        "min_at": float(z[i]),
        "min_value": float(silu(z[i])),
        "rows": [{"g": g, "sigmoid(g)": float(sigmoid(g)), "SiLU(g)": float(silu(g)), "h = SiLU(g) * u": float(silu(g) * u)}
                 for g in gate_inputs],
        "u": u,
    }


def plot_silu(path=os.path.join(HERE, "figures", "silu_gate.png")):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    z = np.linspace(-6, 4, 801)
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4.2))
    a.plot(z, np.maximum(z, 0), color="#9e9e9e", lw=2, label="ReLU(z) = max(0, z)")
    a.plot(z, sigmoid(z), color="#1e88e5", lw=2, label="sigmoid σ(z): a true 0–1 gate")
    a.plot(z, silu(z), color="#c62828", lw=2.4, label="SiLU(z) = z · σ(z)")
    t = silu_table()
    a.scatter([t["min_at"]], [t["min_value"]], color="#c62828", zorder=5)
    a.annotate(f"minimum {t['min_value']:.3f}\nat z = {t['min_at']:.2f}", (t["min_at"], t["min_value"]),
               xytext=(-5.8, 1.2), fontsize=8.5, arrowprops=dict(arrowstyle="->", lw=0.8))
    a.axhline(0, color="k", lw=0.5)
    a.axvline(0, color="k", lw=0.5)
    a.set(xlabel="z", ylabel="activation", title="SiLU vs ReLU vs sigmoid", ylim=(-0.6, 4.2))
    a.legend(fontsize=8.5, loc="upper left", bbox_to_anchor=(0, 0.85))

    u = t["u"]
    b.plot(z, silu(z) * u, color="#c62828", lw=2.4, label=f"h = SiLU(g) · u   (u = {u:g})")
    b.plot(z, sigmoid(z) * u, color="#1e88e5", lw=1.6, ls="--", label=f"h = σ(g) · u   (GLU, capped at u)")
    b.axhline(u, color="#9e9e9e", lw=1, ls=":")
    b.text(-5.9, u + 0.15, "u unchanged (gate = 1)", fontsize=8, color="#555")
    for r in t["rows"]:
        b.scatter([r["g"]], [r["h = SiLU(g) * u"]], color="k", zorder=5)
        b.annotate(f"g={r['g']:g}: h={r['h = SiLU(g) * u']:.2f}", (r["g"], r["h = SiLU(g) * u"]),
                   xytext={3.0: (-82, -2), -4.0: (-12, -16)}.get(r["g"], (6, 6)), textcoords="offset points", fontsize=8)
    b.axhline(0, color="k", lw=0.5)
    b.axvline(0, color="k", lw=0.5)
    b.set(xlabel="gate input g = (W_gate x)_j", ylabel="gated feature h_j", title="what \"scaling\" means: one feature, u = 2",
          ylim=(-0.9, 6.4))
    b.legend(fontsize=8.5, loc="upper left")
    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


# ------------------------------------------------------------------------------- Q3, Q4: linear attention + state

def linear_vs_softmax(n=12, d=8, seed=0):
    """Causal linear attention in its parallel form equals the recurrent form S_t = S_{t-1} + phi(k_t) v_t^T."""
    rng = np.random.default_rng(seed)
    Q, K, V = (rng.normal(size=(n, d)) for _ in range(3))
    mask = np.tril(np.ones((n, n), bool))

    soft = softmax(np.where(mask, Q @ K.T / np.sqrt(d), -np.inf)) @ V           # the usual O(n^2) form

    fq, fk = elu_plus_one(Q), elu_plus_one(K)
    A = np.where(mask, fq @ fk.T, 0.0)                                          # n x n, but no softmax
    parallel = (A @ V) / A.sum(1, keepdims=True)

    S, z, rec = np.zeros((d, d)), np.zeros(d), []
    for t in range(n):                                                           # one token at a time
        S += np.outer(fk[t], V[t])                                               # the state: d x d, fixed size
        z += fk[t]                                                               # the normalizer: d numbers
        rec.append(fq[t] @ S / (fq[t] @ z))
    rec = np.array(rec)
    return {
        "parallel_vs_recurrent_max_diff": float(np.abs(parallel - rec).max()),
        "linear_vs_softmax_max_diff": float(np.abs(parallel - soft).max()),      # a different model, not an approximation
        "state_shape": S.shape,
        "phi_min": float(min(fq.min(), fk.min())),                               # > 0, so every weight is positive
    }


def attention_costs(d=128, ns=(1_000, 8_192, 131_072)):
    """Multiply-adds for the token-mixing step of one head (projections excluded)."""
    return [{"n": n, "softmax n^2 d": 2 * n * n * d, "linear n d^2": 2 * n * d * d,
             "ratio": n / d} for n in ns]


def linear_state_sizes(n_layers=32, n_kv_heads=8, head_dim=128, bytes_per=2):
    state = head_dim * head_dim
    total = n_layers * n_kv_heads * (state + head_dim)                           # S and z per K/V head
    kv_per_token = n_layers * n_kv_heads * head_dim * 2
    return {
        "states_per_layer": n_kv_heads,
        "state_shape": (head_dim, head_dim),
        "state_bytes_total": total * bytes_per,
        "kv_cache_bytes_per_token": kv_per_token * bytes_per,
        "break_even_tokens": total / kv_per_token,                               # beyond this the state is smaller
    }


# ------------------------------------------------------------------------------------ Q6, Q7: KV cache and dilution

def kv_cache_reads(context=120_000, n_layers=32, n_kv_heads=8, head_dim=128, bytes_per=2, weights_params=8.03e9,
                   bandwidth=3.35e12):
    per_token = n_layers * n_kv_heads * head_dim * 2 * bytes_per
    cache = per_token * context
    weights = weights_params * bytes_per
    step = (cache + weights) / bandwidth
    return {
        "tables": {"K": n_layers * n_kv_heads, "V": n_layers * n_kv_heads, "shape": f"t x {head_dim}"},
        "bytes_per_token_KiB": per_token / 1024,
        "cache_GB": cache / 1e9,
        "cache_GiB": cache / 2**30,
        "weights_GB": weights / 1e9,
        "ms_per_token_batch_1": 1e3 * step,
        "tokens_per_s_ceiling": 1 / step,
    }


def dilution(gaps=(0.0, 5.0, 10.0, 15.0), ns=(2, 100, 100_000), d=64, seed=0):
    """Weight on one 'needle' row whose score is `gap` above n - 1 equal rows.

    softmax: e^gap / (e^gap + n - 1), so a gap of about ln(n) keeps half the weight however long the context is.
    linear (elu+1): the weights are ratios phi(q).phi(k), with no exponential, so the needle's share falls like 1/n.
    """
    soft = {n: {g: float(np.exp(g) / (np.exp(g) + n - 1)) for g in gaps} for n in ns}
    rng = np.random.default_rng(seed)
    q = rng.normal(size=d)
    needle = q * 2.0                                                              # a key strongly aligned with q
    lin, gap_same = {}, float(q @ needle / np.sqrt(d))
    for n in ns:
        keys = rng.normal(size=(n - 1, d))
        s_needle = float(elu_plus_one(q) @ elu_plus_one(needle))
        s_rest = elu_plus_one(keys) @ elu_plus_one(q)
        lin[n] = s_needle / (s_needle + s_rest.sum())
        # the same keys under softmax, for comparison
        sc = np.concatenate([[q @ needle], keys @ q]) / np.sqrt(d)
        soft[n]["same keys"] = float(softmax(sc)[0])
    return {"softmax": soft, "linear": lin, "needle_gap": gap_same, "gap_for_half_weight": {n: float(np.log(n - 1)) if n > 2 else 0.0
                                                                     for n in ns}}


# -------------------------------------------------------------------------------------- Q8: shared projections

def per_position_weights(d=4096, q_out=4096, kv_out=1024, n_layers=32, positions=8192):
    per_layer = d * q_out + 2 * d * kv_out
    return {"shared_qkv_params": per_layer * n_layers, "per_position_qkv_params": per_layer * n_layers * positions}


def main():
    t = silu_table()
    print(f"Q2  SiLU minimum {t['min_value']:.4f} at z = {t['min_at']:.3f}; scaling one feature u = {t['u']:g}")
    for r in t["rows"]:
        print("    " + "  ".join(f"{k} = {v:7.3f}" for k, v in r.items()))

    print("\nQ3  causal linear attention, parallel form vs recurrent (state) form")
    for k, v in linear_vs_softmax().items():
        print(f"    {k:32s} {v}")
    print("    token-mixing multiply-adds per head, d = 128")
    for r in attention_costs():
        print(f"    n = {r['n']:>7,}: softmax {r['softmax n^2 d']:.2e}, linear {r['linear n d^2']:.2e}  "
              f"(softmax / linear = n / d = {r['ratio']:.0f})")

    s = linear_state_sizes()
    print(f"\nQ5  linear attention with Llama 3 8B shapes: {s['states_per_layer']} states of {s['state_shape']} per layer,"
          f" {s['state_bytes_total'] / 2**20:.2f} MiB in total, at any context length")
    print(f"    the KV cache is {s['kv_cache_bytes_per_token'] / 1024:.0f} KiB per token, so it passes the state's size"
          f" after {s['break_even_tokens']:.1f} tokens")

    k = kv_cache_reads()
    print(f"\nQ6  KV cache tables: {k['tables']}")
    print(f"Q7  at 120,000 tokens: {k['bytes_per_token_KiB']:.0f} KiB/token -> cache {k['cache_GB']:.1f} GB"
          f" ({k['cache_GiB']:.1f} GiB) read for every new token, plus {k['weights_GB']:.1f} GB of weights")
    print(f"    at 3.35 TB/s: {k['ms_per_token_batch_1']:.1f} ms per token, at most {k['tokens_per_s_ceiling']:.0f} tokens/s"
          f" at batch 1")

    dl = dilution()
    print("\nQ7  weight on the one relevant row (softmax, score gap above n - 1 equal rows);"
          f" 'same keys' = random keys, needle gap {dl['needle_gap']:.1f}")
    for n, row in dl["softmax"].items():
        print(f"    n = {n:>7,}: " + "  ".join(f"gap {g}: {w:.3g}" if not isinstance(g, str) else f"{g}: {w:.3g}"
                                            for g, w in row.items())
              + f"  | linear (elu+1), same keys: {dl['linear'][n]:.3g}")

    p = per_position_weights()
    print(f"\nQ8  Llama 3 8B Q/K/V weights: {p['shared_qkv_params'] / 1e6:.0f} M shared;"
          f" {p['per_position_qkv_params'] / 1e12:.1f} T if every one of 8,192 positions had its own")

    if "--plot" in sys.argv:
        print("\nwrote", os.path.relpath(plot_silu(), HERE))


if __name__ == "__main__":
    main()
