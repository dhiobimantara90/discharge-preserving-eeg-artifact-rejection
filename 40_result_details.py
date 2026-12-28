"""
40_result_details.py -- Contribution of the pathology-aware score, sensitivity per artifact type of TUEV, equal weight per file
cluster, and focal against generalized discharges of vEpiSet. Stored predictions only; no network is run.
SCORE    joint detectors with the plain score (w = 0) and with the exponent chosen on validation data, against TUAR-only
         (w = 0). TUEV: threshold of 80 % artifact sensitivity on the test set; vEpiSet: threshold of the TUAR validation set.
CI       cluster (TUEV) or patient (vEpiSet) bootstrap, B = 10000, seed 42, thresholds fixed, one draw for all folds,
         not adjusted for multiple comparisons.
OUT      results/result_details.csv
RUN      python 40_result_details.py            (after scripts 12, 14, and 21)
"""
import re, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H)); import common as K, partition as PS
B, NB = K.BIT, 10000; ARCH = ["cnn", "main", "eegnet", "shallow", "conformer"]; FOLDS = range(1, 6)
src = lambda f, end: (lambda t: t[: t.index(end)])((H / f).read_text(encoding="utf-8"))
E = dict(__name__="e", __file__=str(H / "x.py")); exec(src("14_event_bootstrap.py", "def models(fold)"), E)
c = "\n".join(l for l in src("21_vepiset_external.py", "rows, per, reg_rows").splitlines()
              if not re.match(r"\s*(EV\.drop\(|\(H / \"results\" / \"vepiset_events.txt\"\))", l)); assert "to_csv" not in c      # no writing
sys.argv = ["21", "--archs", "cnn", "--folds", "1"]; V = dict(__name__="v", __file__=str(H / "x.py")); exec(c, V)
W = pd.read_csv(H / "results" / "architectures_per_fold.csv").query("cfg == 'tuar+tuev_path-neg' and dataset == 'tuev' and score == 'pathology-aware'").set_index(["arch", "fold"]).w
CFG = {"tuar_only": "tuar_path-none", "plain": "tuar+tuev_path-neg", "chosen": "tuar+tuev_path-neg"}; per = {}
run = lambda a, m, f: H / "runs" / f"{CFG[m]}{'' if a == 'main' else '_' + a}_fold{f}_run1"
exponent = lambda a, m, f: float(W[(a, f)]) if m == "chosen" else 0.0


def tuev(f):
    rec, b = E["unit_index"]("tuev", f)
    for a in ARCH:
        for m in CFG:
            z = np.load(run(a, m, f) / "test_tuev.npz"); P = z["P"].astype(np.float32); s = P[:, 5] * (1 - P[:, 6]) ** exponent(a, m, f)
            cov = z["cov"].astype(np.float32); art, path = E["sets"]("tuev", cov, z["union"]); rej = s >= np.quantile(s[art], 0.2); pat = z["patient"].astype(str)
            g = pd.DataFrame(dict(rec=rec[path], t=PS.link_onsets(rec[path], b[path]), rej=rej[path], pat=pat[path])).groupby(["rec", "t"]).agg(pat=("pat", "first"), lost=("rej", "all"))
            per[("tuev", "complete", a, m, f)] = (g.pat.values, g.lost.values.astype(float))
            for t in ("EYEM", "ARTF"): q = art & (cov[:, B[t]] >= 0.5); per[("tuev", "sens_" + t, a, m, f)] = (pat[q], rej[q].astype(float))


with ThreadPoolExecutor(3) as ex: list(ex.map(tuev, FOLDS))
EV = V["EV"]; gen = EV.region.astype(str).str.startswith("gen").values; normal = {}
for a in ARCH:
    for f in FOLDS:
        for m in CFG:
            d = run(a, m, f); P = np.load(d / "test_vepi.npz")["P"].astype(np.float32); w = exponent(a, m, f)
            rj, _, lost, _ = V["outcomes"](P[:, 5] * (1 - P[:, 6]) ** w, V["tuar_val_threshold"](d, w)); normal[(a, m, f)] = rj[V["NORMAL"]].mean()
            for k, q in (("complete", np.ones(len(gen), bool)), ("focal", ~gen), ("generalized", gen)):
                per[("vepi", k, a, m, f)] = (EV.rec.values[q].astype(str), lost[q].astype(float))
ID, DRAW = {}, {}                        # as in scripts 14 and 21: clusters or patients that hold the events (or the units)
group = lambda ds, k: (ds, k if ds == "tuev" else "events")
for g in {group(k[0], k[1]) for k in per}:
    rng = np.random.default_rng(42); ID[g] = np.array(sorted(set().union(*[set(p) for k, (p, _) in per.items() if group(k[0], k[1]) == g]))); n = len(ID[g])
    DRAW[g] = np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(NB)]).astype(float)


def boot(ds, k, a, m):
    pt, bs, q = [], [], group(ds, k)
    for f in FOLDS:
        p, v = per[(ds, k, a, m, f)]; i = np.searchsorted(ID[q], p); n = len(ID[q]); sm, ct = np.bincount(i, v, n), np.bincount(i, minlength=n).astype(float)
        pt.append(v.mean()); bs.append((DRAW[q] @ sm) / np.maximum(DRAW[q] @ ct, 1))
    return 100 * np.mean(pt), 100 * np.mean(bs, 0)


def equal(a, m): return pd.concat([pd.Series(v).groupby(p).mean() for p, v in (per[("tuev", "complete", a, m, f)] for f in FOLDS)], axis=1).mean(1).sort_index() * 100


R, D = [], {}
def add(ds, k, a, m, t, j, d): R.append(dict(corpus=ds, measure=k, arch=a, score=m, tuar_only=t, joint=j, diff=j - t, lo=np.quantile(d, 0.025), hi=np.quantile(d, 0.975)))
for a in ARCH:
    for ds, k in [("tuev", "complete"), ("tuev", "sens_EYEM"), ("tuev", "sens_ARTF"), ("vepi", "complete"), ("vepi", "focal"), ("vepi", "generalized")]:
        t, T = boot(ds, k, a, "tuar_only")
        for m in ("plain", "chosen"): j, J = boot(ds, k, a, m); add(ds, k, a, m, t, j, J - T); D[(k, a, m)] = J - T
    x, y = equal(a, "tuar_only"), equal(a, "chosen"); d = (y - x).values; n = len(d); r2 = np.random.default_rng(42)
    add("tuev", f"complete, equal weight of {n} clusters", a, "chosen", x.mean(), y.mean(), d[r2.integers(0, n, (NB, n))].mean(1))
    g = [next(r for r in R if r["measure"] == k and r["arch"] == a and r["score"] == "chosen")["diff"] for k in ("focal", "generalized")]; d = D[("generalized", a, "chosen")] - D[("focal", a, "chosen")]
    R.append(dict(corpus="vepi", measure="generalized minus focal", arch=a, score="chosen", diff=g[1] - g[0], lo=np.quantile(d, 0.025), hi=np.quantile(d, 0.975)))
    for m in CFG: R.append(dict(corpus="vepi", measure="units without discharges", arch=a, score=m, joint=100 * np.mean([normal[(a, m, f)] for f in FOLDS])))
R = pd.DataFrame(R); R.to_csv(H / "results" / "result_details.csv", index=False); print(R.round(2).to_string())
