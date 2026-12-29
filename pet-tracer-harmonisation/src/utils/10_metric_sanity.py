"""10_metric_sanity.py
Degenerate-case test of every measure the paper defines (Eqs. CCC, LoA, kappa, z, AUC, Wilson, Holm), with the
same formulas as the analysis scripts, and the interpretation sentence of the paper checked against the output.
Writes results/metric_sanity.json. Usage: python 10_metric_sanity.py <project dir>"""
import sys, json
from pathlib import Path
import numpy as np
from scipy.stats import norm, pearsonr
from sklearn.metrics import cohen_kappa_score, roc_auc_score

P = Path(sys.argv[1]); rng = np.random.default_rng(0)
ccc = lambda a, r: 2 * np.cov(a, r, ddof=0)[0, 1] / (a.var() + r.var() + (a.mean() - r.mean()) ** 2)
def loa(a, r):
    d = a - r; return [d.mean() - 1.96 * d.std(ddof=1), d.mean() + 1.96 * d.std(ddof=1)]
def wilson(k, n):
    z = norm.ppf(.975); c = (k + z * z / 2) / (n + z * z); h = z * np.sqrt(k * (n - k) / n + z * z / 4) / (n + z * z); return [c - h, c + h]
def holm(p):
    p = np.asarray(p); o = np.argsort(p); adj = np.maximum.accumulate(np.minimum(1, p[o] * (len(p) - np.arange(len(p))))); out = np.empty_like(adj); out[o] = adj; return out.tolist()
x = rng.normal(20, 30, 200)
R = {
 "CCC_identical": ccc(x, x.copy()), "CCC_shift_10": ccc(x + 10, x), "pearson_shift_10": pearsonr(x + 10, x)[0],
 "CCC_scale_1.5": ccc(1.5 * x, x),
 "LoA_identical": loa(x, x.copy()), "LoA_shift_10": loa(x + 10, x),
 "kappa_perfect": cohen_kappa_score((x > 15).astype(int), (x > 15).astype(int)),
 "kappa_independent": cohen_kappa_score((x > 15).astype(int), rng.integers(0, 2, 200)),
 "z_of_reference_mean": float((x.mean() - x.mean()) / x.std(ddof=1)),
 "AUC_identical_distributions": roc_auc_score(np.r_[np.zeros(100), np.ones(100)], np.r_[x[:100], x[:100]]),
 "AUC_perfect_separation": roc_auc_score(np.r_[np.zeros(100), np.ones(100)], np.r_[np.zeros(100), np.ones(100)]),
 "AUC_all_ties": roc_auc_score(np.r_[np.zeros(100), np.ones(100)], np.ones(200)),
 "Wilson_k0_n10": wilson(0, 10), "Wilson_k10_n10": wilson(10, 10),
 "Holm_three": holm([0.01, 0.04, 0.03]),
}
checks = {
 "CCC is 1 only when the values are identical (paper, Eq. ccc)": bool(abs(R["CCC_identical"] - 1) < 1e-12 and R["CCC_shift_10"] < 1 and R["CCC_scale_1.5"] < 1 and R["pearson_shift_10"] > 0.999),
 "LoA collapse to 0 for identical values and shift with a constant bias": bool(np.allclose(R["LoA_identical"], 0) and np.allclose(R["LoA_shift_10"], 10)),
 "kappa 1 for perfect agreement, near 0 for chance": bool(R["kappa_perfect"] == 1 and abs(R["kappa_independent"]) < 0.2),
 "z of 0 at the reference mean": R["z_of_reference_mean"] == 0,
 "AUC 0.5 for identical groups and for ties, 1 for perfect separation (Eq. auc)": bool(R["AUC_identical_distributions"] == 0.5 and R["AUC_all_ties"] == 0.5 and R["AUC_perfect_separation"] == 1),
 "Wilson interval stays inside 0 and 1": bool(min(R["Wilson_k0_n10"]) >= -1e-12 and max(R["Wilson_k10_n10"]) <= 1 + 1e-12),
 "Holm monotone and >= raw p": R["Holm_three"] == [0.03, 0.06, 0.06],
}
out = {"date": "2026-10-23", "values": R, "checks": checks, "all_pass": all(checks.values())}
(P / "results").mkdir(exist_ok=True)
(P / "results" / "metric_sanity.json").write_text(json.dumps(out, indent=1, default=float))
print(json.dumps(checks, indent=1), "all_pass", out["all_pass"])
