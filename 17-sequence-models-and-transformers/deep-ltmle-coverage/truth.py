"""True value E[Y^{a=1}_tau] for the dltmle example DGP, by Monte Carlo with n = 10^6 under always-treat."""
import json, sys
import numpy as np
import dltmle

out = {}
for tau in map(int, sys.argv[1:] or ["10", "20", "30"]):
    _, _, _, _, Y = dltmle.example_dgp(np.random.default_rng(12345), 1_000_000, tau, a_cf=1)
    p = float(Y[:, -1, 0].mean())
    out[tau] = dict(truth=p, mc_se=float(np.sqrt(p * (1 - p) / 1_000_000)))
print(json.dumps(out))
