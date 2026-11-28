# Gated MLPs, SiLU, linear attention and the KV cache, question by question

[back to the folder](README.md) · the questions before these: [transformer anatomy, question by question](transformer-anatomy-qa.md) ·
positions during generation: [how RoPE positions tokens](rope-positions.md) · each mechanism in depth:
[inside a modern LLM block](llm-block-mechanisms.md) · numerical checks:
[`gated_mlp_linear_attention.py`](gated_mlp_linear_attention.py)

Written from a chat on 2026-11-28. It follows on from the [anatomy Q&A](transformer-anatomy-qa.md), which already
covers the SwiGLU-vs-MoE point, BERT vs decoders and Llama 3 8B's matrix shapes; this page does not repeat those and
links to them instead. The questions were:

1. What is the difference between the formula for a gated MLP and a regular MLP?
2. What does SiLU stand for, and what does "scaling" by SiLU look like on a graph?
3. In linear attention, everyone shares the same key and value but the query is still different, right?
4. Why is `φ(K)ᵀV` called a *state*?
5. With GQA and a shared state, do we only need `q` for each token at inference?
6. So the KV cache is sharing the `K` and `V` matrices, one per layer per head?
7. Adding one row to a matrix that already has 100K rows means less than adding it to one with 2 rows. Does more
   context make each token worth less?
8. When we predict a new word, how do we then get its query, key and value?

Short answers: (1) a plain MLP applies one activation, `W₂ σ(W₁x + b₁) + b₂`; SwiGLU multiplies two linear views,
`W_down (SiLU(W_gate x) ⊙ W_up x)`, and still uses every weight for every token; (2) Sigmoid Linear Unit,
`z · σ(z)`, and "scaling" means feature `j` is multiplied by `SiLU(g_j)` ([figure](#2-what-does-silu-stand-for-and-what-does-scaling-look-like));
(3) no, sharing K/V across heads is MQA/GQA; linear attention removes the softmax so the sum can be regrouped;
(4) because it is a fixed-size summary of the past, updated one token at a time, like an RNN's hidden state; (5) no,
each token still computes `q`, `k` and `v`, but `k` and `v` are folded into the state and thrown away; (6) no, the cache
stores per-token *vectors*, not weight matrices: one growing `t × 128` table of keys and one of values per layer per
K/V head; (7) partly: softmax is exponential in relevance, so one strongly matching row still wins among 100K, but
weakly separated rows do get diluted, and linear attention dilutes the most; (8) sample a token, look up its
embedding, and run it through all 32 layers; each layer computes that token's own `q`, `k`, `v` from its own input.

```bash
python 17-sequence-models-and-transformers/gated_mlp_linear_attention.py          # under a second, NumPy only
python 17-sequence-models-and-transformers/gated_mlp_linear_attention.py --plot   # also redraws figures/silu_gate.png
```

"Check N" below is the output line labelled `QN`. The Llama 3 8B numbers use the published configuration (32 layers,
8 K/V heads of size 128, 16-bit cache); everything else uses small random matrices.

## 1. What is the difference between a gated MLP and a regular MLP?

```text
regular MLP:   MLP(x)    = W₂ · σ(W₁x + b₁) + b₂                  two matrices, one activation
gated (SwiGLU): SwiGLU(x) = W_down · ( SiLU(W_gate x) ⊙ W_up x )   three matrices, no biases
```

- In the regular MLP, hidden feature `j` is `σ(a_j)`: one linear view of `x`, pushed through a fixed curve.
- In SwiGLU, hidden feature `j` is `SiLU(g_j) · u_j`, with `g = W_gate x` and `u = W_up x`: **two** linear views
  of `x`, one bent by SiLU, multiplied together. `⊙` is element-by-element multiplication.
- `W_down` (like `W₂`) maps the hidden features back to the model width.

The common misconception (from the [anatomy Q&A, Q1](transformer-anatomy-qa.md#1-is-a-gated-mlp-a-gate-on-which-weights-are-used)):
**every weight is still multiplied by every token.** The gate is soft and works per hidden feature, per token: it
decides how much of `u_j` passes, not which matrices run. Skipping weights is what Mixture of Experts does.

## 2. What does SiLU stand for, and what does "scaling" look like?

**SiLU = Sigmoid Linear Unit**: `SiLU(z) = z · σ(z)`, where `σ(z) = 1 / (1 + e^(−z))`. It is the same function as
**Swish** (with β = 1). It is the input times its own sigmoid: for large positive `z`, `σ(z) ≈ 1` and SiLU ≈ `z`
(like ReLU); for large negative `z`, `σ(z) ≈ 0` and SiLU ≈ 0; in between, it is smooth and dips below zero, to a
minimum of **−0.278 at z ≈ −1.28**.

![SiLU vs ReLU vs sigmoid, and h = SiLU(g)·u for u = 2](figures/silu_gate.png)

**"Scaling" means**: for one hidden feature, `h_j = SiLU(g_j) · u_j`. The content `u_j` is multiplied by a number
that depends on the gate input `g_j`. Take `u = 2` (right panel):

| gate input `g` | `σ(g)` | `SiLU(g)` | `h = SiLU(g) · 2` | what happened to `u` |
| --- | --- | --- | --- | --- |
| −4 | 0.018 | −0.072 | **−0.14** | nearly muted (and slightly flipped) |
| 0 | 0.5 | 0 | **0** | fully muted |
| 1 | 0.731 | 0.731 | **1.46** | shrunk |
| 3 | 0.953 | 2.86 | **5.72** | amplified almost 3× |

So the SiLU "gate" is not a 0-to-1 valve: it can mute, shrink, flip a little, or amplify. The dashed curve is the
original GLU, which uses `σ(g)` and so can never pass more than `u`.

## 3. In linear attention, is the key and value shared and only the query different?

No. **Sharing K and V across heads is MQA/GQA**, a different idea ([anatomy Q&A,
Q7](transformer-anatomy-qa.md#7-is-llama-3-8b-32-copies-of-one-block-do-32-query-heads-share-each-kv-head)). In
linear attention every token still has its own `q`, `k`, `v`. What changes is the formula:

```text
softmax attention:  out = softmax(Q Kᵀ / √d) V          the n × n score matrix must be built: O(n² d)
linear attention:   out = φ(Q) (φ(K)ᵀ V)  /  normalizer  multiply K and V first: a d × d matrix,  O(n d²)
```

The softmax stops you from regrouping the product, because `exp` is applied to every score `qᵢ · kⱼ` before they are
summed. Replace `exp(q · k)` with a product of feature maps `φ(q) · φ(k)` and the sum factorizes:

```text
outᵢ = Σⱼ φ(qᵢ)·φ(kⱼ) vⱼ / Σⱼ φ(qᵢ)·φ(kⱼ)  =  φ(qᵢ) [Σⱼ φ(kⱼ) vⱼᵀ]  /  φ(qᵢ) [Σⱼ φ(kⱼ)]
```

The bracket does not depend on `i`, so it is computed once and every query reuses it.

**`φ(z) = ELU(z) + 1`** (Katharopoulos et al. 2020), applied element by element. **ELU** (Exponential Linear Unit)
is `z` for `z > 0` and `e^z − 1` for `z ≤ 0`, so it is smooth and bottoms out at −1. **The `+1` makes `φ` strictly
positive** (between 0 and 1 for negative inputs, `z + 1` above), so every weight `φ(q)·φ(k)` is positive and the
normalizer can never be zero or flip sign, just as `exp` guarantees in softmax.

Costs per head for the token-mixing step, `d = 128` (check 3; the ratio is `n / d`):

| context `n` | softmax `≈ 2n²d` | linear `≈ 2nd²` | softmax / linear |
| --- | --- | --- | --- |
| 1,000 | 2.6 × 10⁸ | 3.3 × 10⁷ | 8 |
| 8,192 | 1.7 × 10¹⁰ | 2.7 × 10⁸ | 64 |
| 131,072 | 4.4 × 10¹² | 4.3 × 10⁹ | 1,024 |

Linear attention is a **different model**, not an approximation of softmax attention: on the same `Q, K, V` the two
outputs differ by up to 0.95 in check 3. It trades the sharp, exponential selection of softmax for speed (see Q7).

## 4. Why is `φ(K)ᵀV` called a state?

Write the causal version token by token. Token `t` may only see tokens `1..t`, so:

```text
S_t = S_{t−1} + φ(k_t) v_tᵀ        a d × d matrix (128 × 128)
z_t = z_{t−1} + φ(k_t)             a d-vector, the normalizer
out_t = φ(q_t)ᵀ S_t  /  φ(q_t)ᵀ z_t
```

`S` earns the name **state** for the same three reasons an RNN's hidden state does:

- **Fixed size.** `d × d` whether the past is 10 tokens or 10 million.
- **Sufficient.** Everything the future needs from the past is in `S_t` (and `z_t`); the old keys and values can be
  discarded. Check 3 shows the recurrent form matches the all-at-once form to 2 × 10⁻¹⁶.
- **Recurrent.** It is updated by one rule per token: add the new outer product.

It is also an **associative memory**: each `φ(k) vᵀ` writes "value `v` under address `k`", and reading with
`φ(q)ᵀ S` retrieves a mix of values whose keys match `q`. Because all writes are added into one fixed matrix, old
memories blur together and cannot be overwritten, which is what newer models fix:

- **RetNet** and **Mamba-2** multiply `S` by a decay before each write (forgetting).
- **DeltaNet / Gated DeltaNet** use the delta rule, which first erases what is stored under `k` and then writes
  `v`; Gated DeltaNet adds decay. Qwen3-Next uses it in 3 of every 4 layers
  ([architecture survey](llm-architecture-design.md)).
- **RWKV** uses a per-channel decaying state in the same spirit.

**On the normalizer:** `S` is the *numerator*. The denominator `φ(q)ᵀ z` plays the role of softmax's sum over
`exp` scores. It is numerically awkward (it can get tiny), so RetNet and Mamba-2 drop it and normalize the output
with a GroupNorm/RMSNorm instead.

## 5. With GQA and a shared state, do we only need `q` per token at inference?

Not quite, and the formula in the question had a slip: the state is built from **keys and values**,
`S = φ(K)ᵀ V`, not `Q` and `V`. At inference, each new token still computes all three, `q_t`, `k_t`, `v_t`:

1. `k_t` and `v_t` are **written** into the state, `S ← S + φ(k_t) v_tᵀ`, and then thrown away.
2. `q_t` **reads** from the updated state, `out_t = φ(q_t)ᵀ S`, and is thrown away too.

So nothing is stored per token; that is the whole saving. Combining with GQA: each K/V head has its own state, and
the 4 query heads in its group all read that one state. A model with Llama 3 8B's shapes would hold
**8 states of 128 × 128 per layer**, 8.1 MiB in total in 16-bit at any context length. Its KV cache is 128 KiB per
token, so it is already bigger than all the states after **about 64 tokens** (check 5).

## 6. Is the KV cache sharing the `K` and `V` matrices, one per layer per head?

Close on the bookkeeping, off on what is stored. The KV cache stores **per-token vectors**, `kᵢ = W_K xᵢ` and
`vᵢ = W_V xᵢ` (after RoPE for keys), not the weight matrices `W_K`, `W_V`; those are fixed parameters and never cached.
(The [anatomy Q&A, Q6](transformer-anatomy-qa.md#6-does-every-token-have-its-own-w_q-w_k-w_v-what-does-the-kv-cache-store)
has the full story and a check that cached decoding equals a full recompute.)

For each layer and each **K/V head** there is one table of keys and one of values. Each table is `t × 128`, one row
per token so far. Llama 3 8B has 32 layers × 8 K/V heads, so **256 K tables and 256 V tables**. Nothing is shared
*across layers*: each layer's keys come from that layer's input. (Cross-layer KV sharing, CLA and YOCO, is a
research variant that does share them.)

Rows never change once written. The causal mask means later tokens cannot affect an earlier token's `k` and `v`, and
RoPE has already rotated each key by its fixed position ([RoPE note
§3](rope-positions.md#3-generation-prefill-the-kv-cache-and-a-counter)). That immutability is also what makes
**prefix caching** work: two requests with the same system prompt can reuse the same rows.

## 7. Does each new row matter less when the cache already has 100K rows?

Two separate things are going on.

**Cost: each step appends one row, but the new query reads every row.** The new token's `q` is scored against all `t`
cached keys, the softmax sum is recomputed for that query, and all `t` values are mixed. That is `O(t)` work per
token and `O(n²)` over a whole generation. At 120,000 tokens Llama 3 8B's cache is 128 KiB × 120,000 =
**15.7 GB (14.6 GiB), and all of it is read for every generated token**, on top of 16.1 GB of weights (check 7). On a
GPU with 3.35 TB/s of memory bandwidth (H100 SXM) that is about 9.5 ms per token, a ceiling of about 105 tokens/s for
one sequence. Long-context generation is limited by **memory bandwidth**, not arithmetic. Linear attention's cost per
token is `O(1)` in `t`.

**Value: partly yes, but much less than "one row in 100K".** The weight row `j` gets is

```text
a_ij = exp(s_ij) / Σ_l exp(s_il),     s_ij = qᵢ · kⱼ / √d
```

Here `i` is the query (one row of the score matrix) and `j` runs over all the earlier tokens, i.e. all the *rows* of
`K` (which are the columns of the score matrix `QKᵀ`). Because the weight is **exponential in the score**, a row
that matches much better than the rest keeps most of the weight however many rows there are (check 7):

| weight on one row whose score is `gap` above `n − 1` equal rows | gap 0 | gap 5 | gap 10 | gap 15 |
| --- | --- | --- | --- | --- |
| n = 2 | 0.5 | 0.99 | 1.0 | 1.0 |
| n = 100 | 0.01 | 0.60 | 1.0 | 1.0 |
| n = 100,000 | 0.00001 | 0.0015 | 0.18 | 0.97 |

A gap of about `ln n` (11.5 at 100K) keeps half the weight. That is why needle-in-a-haystack retrieval works.
Dilution is real when the scores are **flat**: if nothing stands out, 100K weak matches share the weight and each
gets almost nothing. Some long-context models multiply the scores by a factor that grows with `log n` to keep
attention sharp. Separately, "lost in the middle" (Liu et al. 2023) shows models use the start and end of a long
context better than the middle.

**Linear attention dilutes most**, because `φ(q)·φ(k)` has no exponential to separate a strong match from many weak
ones. With the same random keys at n = 100,000, softmax still puts 0.81 on a strongly aligned row; linear attention
puts 0.00002 on it (check 7). That is the price of the fixed-size state.

## 8. When a new word is predicted, where do its query, key and value come from?

A small correction first: the model does not predict a new vector `x` directly. It predicts a **token**, and that
token's `x`, and from it its `q`, `k`, `v`, are then built the usual way:

1. **Logits.** The last position's final vector goes through the final RMSNorm and the unembedding matrix
   (4096 × 128,256): one score per vocabulary entry.
2. **Sample** a token ID from the softmax of the logits (greedy, temperature, top-p…).
3. **Embed.** Look up that ID's row in the embedding table: a fresh 4096-vector `x_t`.
4. **Run it through all 32 layers.** In each layer, from *that layer's* input `h = RMSNorm(x)`:
   `q_t = W_Q h`, `k_t = W_K h`, `v_t = W_V h`; apply RoPE at position `t` to `q_t` and `k_t`; append `k_t`, `v_t` to
   that layer's cache; attend with `q_t` over the cache; add the MLP; pass the result to the next layer.
5. The new top-layer vector gives the next logits, and the loop repeats.

So the new token's `q`, `k`, `v` are different in every layer, because each layer sees a different, more processed
version of the token.

**Why the same `W_Q`, `W_K`, `W_V` for every token and position?** The weights are shared across all tokens and
positions, differ per layer, and are split into heads by slicing their output columns. Weights per position would
not work:

- No weights would exist for a position never seen in training, so the model could not run past its training length.
- No generalization: "cat" at position 7 and at position 700 would be processed by unrelated parameters.
- Size: Llama 3 8B's Q/K/V projections are 805 M parameters; one copy per position for 8,192 positions would be
  **6.6 trillion** (check 8).

Position enters through RoPE instead, as a rotation, not through the weights. It is the same idea as a CNN sliding
one filter over every location, or an RNN reusing one cell at every time step.

## Corrections to the original chat

- The 120K-token figure was given as "about 15 GB per token". More precisely: the cache *holds* 128 KiB per token
  and is 15.7 GB (14.6 GiB) at 120,000 tokens, and that whole 15.7 GB is *read* once per generated token.
- "In the softmax, `i` is any row and `j` runs over all rows, not columns" needs a qualifier: `j` runs over the rows
  of `K` and `V`, which are the columns of the `n × n` score matrix.
- Mamba-2 and RetNet do not just "drop the normalizer": both also add a decay on the state, which is the bigger
  change, and they normalize the output (GroupNorm/RMSNorm) instead.
- The O(1) cost for linear attention is per token *in the context length*; each step still costs `O(d²)` per head.

## References

- Shazeer 2020, *GLU Variants Improve Transformer*; Dauphin et al. 2017, *Language Modeling with Gated Convolutional
  Networks* (GLU).
- Hendrycks & Gimpel 2016, *Gaussian Error Linear Units* (introduces SiLU); Elfwing et al. 2018 (SiLU in RL);
  Ramachandran et al. 2017, *Searching for Activation Functions* (Swish).
- Clevert et al. 2016, *Fast and Accurate Deep Network Learning by Exponential Linear Units* (ELU).
- Katharopoulos et al. 2020, *Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention*.
- Schlag et al. 2021, *Linear Transformers Are Secretly Fast Weight Programmers*; Yang et al. 2024, *Parallelizing
  Linear Transformers with the Delta Rule* (DeltaNet); Yang et al. 2025, *Gated Delta Networks*.
- Sun et al. 2023, *Retentive Network* (RetNet); Dao & Gu 2024, *Transformers are SSMs* (Mamba-2); Peng et al. 2023,
  *RWKV*.
- Shazeer 2019 (MQA); Ainslie et al. 2023 (GQA); Brandon et al. 2024 (CLA); Sun et al. 2024, *You Only Cache Once*
  (YOCO).
- Liu et al. 2023, *Lost in the Middle: How Language Models Use Long Contexts*.
- Llama Team 2024, *The Llama 3 Herd of Models*; `config.json` of `meta-llama/Meta-Llama-3-8B`.
