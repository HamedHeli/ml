"""One Monte Carlo replication of the Deep LTMLE coverage study.

For a given (tau, seed): simulate n observations from the dltmle package's example DGP
(survival outcome with censoring, always-treat regime a_t = 1), fit Deep LTMLE, and record
the estimate and Wald SE for several pre-specified variants:

  initial      : TD-transformer plug-in, no targeting (the "Deep LTMLE" row of the paper's Table 1)
  common       : + common-epsilon targeting (package default; clip cumulative weights at 100)
  common_noclip: same fit, weights clipped at 1e6 instead of 100
  seq          : + sequential per-time epsilon targeting (paper's dagger variant)
  cf2_common   : 2-fold cross-fitting (train on one half, target + evaluate on the other), common eps

Plus diagnostics on the cumulative weights.
"""
import argparse, json, os, sys, time, logging, warnings, contextlib, io

warnings.filterwarnings("ignore")
for name in ["lightning", "lightning.pytorch", "lightning.fabric"]:
    logging.getLogger(name).setLevel(logging.ERROR)

import numpy as np
import torch
import lightning.pytorch as pl
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dltmle
from dltmle.function.fit import DatasetWLACYa
from dltmle_patched import DeepLTMLE

HP = dict(dim_emb=16, dim_emb_time=8, dim_emb_type=8, hidden_size=32, num_layers=2, nhead=4,
          dropout=0.0, learning_rate=1e-3, alpha=0.1, beta=0.1, max_epochs=100, batch_size=64)


def trainer(epochs):
    return pl.Trainer(max_epochs=epochs, accelerator="cpu", logger=False, enable_checkpointing=False,
                      enable_progress_bar=False, enable_model_summary=False)


def train(ds, tau, hp, seed):
    dltmle.utils.seed_everything(seed)
    base = ds.dataset if isinstance(ds, Subset) else ds
    m = DeepLTMLE(base.dim_static, base.dim_dynamic, tau, **hp)
    tr = trainer(hp["max_epochs"])
    tr.fit(m, DataLoader(ds, batch_size=hp["batch_size"], shuffle=True))
    return m, tr


def evaluate(m, tr, ds_eval, tau, targeting, hp, clip=100.0):
    """Target on ds_eval and return (est, ic, diagnostics). Resets epsilon first."""
    m.clip = clip
    m.eps = torch.nn.Parameter(torch.zeros(tau), requires_grad=False)
    ld = DataLoader(ds_eval, batch_size=hp["batch_size"], shuffle=False)
    with contextlib.redirect_stdout(io.StringIO()):
        if targeting == "common":
            m.solve_canonical_gradient_common_eps(tr, ld, tau, stop_pnic_se_ratio=True)
        elif targeting == "seq":
            m.solve_canonical_gradient(tr, ld, tau)
        preds = tr.predict(m, ld)
        est, se, ic = m.get_estimates_from_prediction(preds, ld, verbose=False)
    g = torch.cat([p["g"] for p in preds]).numpy()[:, 1:, 0]
    diag = dict(g_max=float(g.max()), g_p99=float(np.quantile(g, 0.99)),
                frac_clipped=float((g >= clip - 1e-6).mean()),
                pnic=float(ic.mean()), eps=float(m.eps.mean()))
    return float(est), np.asarray(ic, dtype=float), diag


def truth(tau, n=1_000_000):
    _, _, _, _, Y = dltmle.example_dgp(np.random.default_rng(12345), n, tau, a_cf=1)
    return float(Y[:, -1, 0].mean())


def one_rep(tau, seed, n, hp, variants):
    W, L, A, C, Y = dltmle.example_dgp(np.random.default_rng(seed), n, tau)
    a = np.ones_like(A)
    ds = DatasetWLACYa(W, L, A, C, Y, a)
    out = {}
    t0 = time.time()
    m, tr = train(ds, tau, hp, seed)
    for name, targ, clip in [("initial", "none", 100.0), ("common", "common", 100.0),
                             ("common_noclip", "common", 1e6), ("seq", "seq", 100.0)]:
        if name in variants:
            est, ic, d = evaluate(m, tr, ds, tau, targ, hp, clip)
            out[name] = dict(est=est, se=float(np.sqrt((ic ** 2).mean() / n)), **d)
    out["t_full"] = time.time() - t0
    if "cf2_common" in variants:
        t0 = time.time()
        idx = np.random.default_rng(seed + 7).permutation(n)
        folds = [idx[: n // 2], idx[n // 2:]]
        ests, ics = [], []
        for k in range(2):
            mk, trk = train(Subset(ds, folds[1 - k]), tau, hp, seed + 100 + k)
            est, ic, _ = evaluate(mk, trk, Subset(ds, folds[k]), tau, "common", hp)
            ests.append(est); ics.append(ic - ic.mean())
        ic_all = np.concatenate(ics)
        out["cf2_common"] = dict(est=float(np.mean(ests)), se=float(np.sqrt((ic_all ** 2).mean() / n)))
        out["t_cf"] = time.time() - t0
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tau", type=int, required=True)
    ap.add_argument("--seeds", type=str, required=True, help="e.g. 0-9")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--variants", type=str, default="initial,common,common_noclip,seq,cf2_common")
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args()
    torch.set_num_threads(1)
    hp = dict(HP, max_epochs=args.epochs)
    lo, hi = map(int, args.seeds.split("-"))
    variants = set(args.variants.split(","))
    with open(args.out, "a") as f:
        for seed in range(lo, hi + 1):
            r = one_rep(args.tau, seed, args.n, hp, variants)
            r.update(tau=args.tau, seed=seed, n=args.n, epochs=args.epochs)
            f.write(json.dumps(r) + "\n"); f.flush()
            print(json.dumps(r), flush=True)
