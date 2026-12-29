"""
07_seed_sensitivity.py  (RQ1, RQ2, RQ4 robustness; EXP207, added 23 Oct 2026, post hoc)
---------------------------------------------------------------------------------------
The cross-validated Centiloid calibration (Algorithm 1, EXP201) and the cross-fitted tau z-scores (Algorithm 2,
EXP202) depend on a random assignment of scans to folds (seed 7 in the paper). This script repeats both procedures,
unchanged, under five pre-listed fold seeds (7, 11, 23, 42, 101; seed 7 reproduces EXP201/EXP202) and reports the
headline quantities per seed and as mean and standard deviation over the five seeds:
  Centiloid agreement (pooled r, CCC, mean difference, limits of agreement), amyloid status (kappa, accuracy,
  number of discordant scans), amyloid-positive share per clinical group, Kruskal-Wallis p for the meta-temporal z
  across tracers in amyloid-negative normal participants, A+T+ share in dementia, and the AUC (normal vs dementia)
  of the Centiloid and of the tau meta-temporal z. No bootstrap here (point estimates per seed).
Inputs: dataset/metadata/{features_v2, meta_v2, validation_amyloid_pairs}.csv (same as EXP201/EXP202).
Output: experiments/<EXP id>/{per_seed.csv, summary.csv, command.txt, config.json}
Usage: python 07_seed_sensitivity.py <project dir> <EXP id>
"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import pearsonr, kruskal
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.metrics import cohen_kappa_score, roc_auc_score

P = Path(sys.argv[1]); E = P / "experiments" / sys.argv[2]
if E.exists(): sys.exit(f"{E} exists - experiments are never overwritten")
M = P / "dataset" / "metadata"
SEEDS = [7, 11, 23, 42, 101]
f = pd.read_csv(M / "features_v2.csv", usecols=["NACCID", "label", "amy_comp_global", "tau_comp_meta_temporal"])
m = pd.read_csv(M / "meta_v2.csv", usecols=["NACCID", "amy_tracer", "amy_qc_ok", "tau_tracer", "tau_qc_ok"])
ref = pd.read_csv(M / "validation_amyloid_pairs.csv", usecols=["NACCID", "AMYLOID_STATUS", "CENTILOIDS"])
d0 = m[m.amy_qc_ok == 1].merge(f, on="NACCID").merge(ref, on="NACCID", how="left")
d0 = d0[d0.CENTILOIDS.notna() & d0.AMYLOID_STATUS.notna()].reset_index(drop=True)
t0 = m[m.tau_qc_ok == 1].merge(f, on="NACCID").reset_index(drop=True)


def best_cut(cl, st):
    grid = np.unique(np.round(cl, 1))
    k = [cohen_kappa_score(st, (cl >= c).astype(int)) for c in grid]
    return grid[int(np.argmax(k))]


rows = []
for seed in SEEDS:
    d = d0.copy(); d["cl_oof"] = np.nan; d["pos_oof"] = np.nan
    for _, g in d.groupby("amy_tracer"):
        idx = g.index.to_numpy()
        for tr, te in KFold(10, shuffle=True, random_state=seed).split(idx):
            a, b = idx[tr], idx[te]
            coef = np.polyfit(d.loc[a, "amy_comp_global"], d.loc[a, "CENTILOIDS"], 1)
            d.loc[b, "cl_oof"] = np.polyval(coef, d.loc[b, "amy_comp_global"])
            cut = best_cut(np.asarray(np.polyval(coef, d.loc[a, "amy_comp_global"])), d.loc[a, "AMYLOID_STATUS"].astype(int).to_numpy())
            d.loc[b, "pos_oof"] = (d.loc[b, "cl_oof"] >= cut).astype(int)
    a_, r_ = d.cl_oof.to_numpy(), d.CENTILOIDS.to_numpy(float)
    s_, p_ = d.AMYLOID_STATUS.astype(int).to_numpy(), d.pos_oof.astype(int).to_numpy()
    diff = a_ - r_
    row = dict(seed=seed, n_amyloid=len(d), pearson_r=pearsonr(a_, r_)[0],
               ccc=2 * np.cov(a_, r_, ddof=0)[0, 1] / (a_.var() + r_.var() + (a_.mean() - r_.mean()) ** 2),
               bias=diff.mean(), loa_low=diff.mean() - 1.96 * diff.std(ddof=1), loa_high=diff.mean() + 1.96 * diff.std(ddof=1),
               kappa=cohen_kappa_score(s_, p_), accuracy=(s_ == p_).mean(), n_discordant=int((s_ != p_).sum()))
    for lab, name in ((0, "normal"), (1, "mci"), (2, "dementia")):
        row[f"apos_{name}"] = d.loc[d.label == lab, "pos_oof"].mean()
    row["auc_cl_cn_ad"] = roc_auc_score((d.loc[d.label.isin([0, 2]), "label"] == 2).astype(int), d.loc[d.label.isin([0, 2]), "cl_oof"])
    # tau cross-fitted z (Algorithm 2) with the same seed
    t = t0.merge(d[["NACCID", "pos_oof"]], on="NACCID", how="left").reset_index(drop=True)
    t["z"] = np.nan
    strata = t.tau_tracer + "_" + t.label.astype(str)
    for tr_i, te_i in StratifiedKFold(5, shuffle=True, random_state=seed).split(t, strata):
        tr_d = t.iloc[tr_i]
        for tr in t.tau_tracer.unique():
            r = tr_d[(tr_d.tau_tracer == tr) & (tr_d.label == 0) & (tr_d.pos_oof == 0)]
            if len(r) < 8: r = tr_d[(tr_d.tau_tracer == tr) & (tr_d.label == 0)]
            te = [i for i in te_i if t.at[i, "tau_tracer"] == tr]
            t.loc[te, "z"] = (t.loc[te, "tau_comp_meta_temporal"] - r.tau_comp_meta_temporal.mean()) / r.tau_comp_meta_temporal.std(ddof=1)
    g = t[(t.label == 0) & (t.pos_oof == 0)]
    row["p_kw_z_aneg_normal"] = kruskal(*[x.z.to_numpy() for _, x in g.groupby("tau_tracer")]).pvalue
    both = t[t.pos_oof.notna() & (t.label == 2)]
    row["apos_tpos_dementia"] = ((both.pos_oof == 1) & (both.z > 2)).mean()
    cn_ad = t[t.label.isin([0, 2])]
    row["auc_tau_mt_z_cn_ad"] = roc_auc_score((cn_ad.label == 2).astype(int), cn_ad.z)
    rows.append(row)
R = pd.DataFrame(rows)
S = R.drop(columns="seed").agg(["mean", "std", "min", "max"]).T.reset_index().rename(columns={"index": "quantity"})
E.mkdir(parents=True)
R.to_csv(E / "per_seed.csv", index=False); S.to_csv(E / "summary.csv", index=False)
(E / "command.txt").write_text(" ".join(["python"] + sys.argv) + "\n")
(E / "config.json").write_text(json.dumps({"script": "07_seed_sensitivity.py", "seeds": SEEDS, "inputs": ["features_v2.csv", "meta_v2.csv", "validation_amyloid_pairs.csv"],
                                           "procedures": "Algorithm 1 (10-fold per tracer) and Algorithm 2 (5-fold stratified) unchanged; seed varied", "post_hoc": True, "date": "2026-10-23"}, indent=1))
pd.set_option("display.width", 250); print(R.round(4).to_string(index=False)); print(S.round(4).to_string(index=False))
