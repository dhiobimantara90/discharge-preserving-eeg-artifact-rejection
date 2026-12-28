"""34_label_dose_statistics.py -- Statistics of the label-dose experiment (Supplementary Table S10): means over folds, patient-cluster
bootstrap (B = 10000, seed 42), Holm adjustment over four doses, rank correlation per fold.
IN   results/label_dose_fold<f>.csv, results/label_dose_events_fold<f>.csv.gz (33_label_dose_analysis.py; not in the repository)
RUN  python 34_label_dose_statistics.py 1,2,3,4,5"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr
O = Path(__file__).resolve().parent; F = [int(f) for f in sys.argv[1].split(",")]; NB = 10000; DOSE = ["0", "10", "25", "50", "100"]
E = pd.concat([pd.read_csv(O / "results" / f"label_dose_events_fold{f}.csv.gz", dtype={"dose": str, "pat": str}) for f in F]); R = pd.concat([pd.read_csv(O / "results" / f"label_dose_fold{f}.csv", dtype={"dose": str}) for f in F])
E.loc[E.dose == "TUAR-only", "score"] = "TUAR-only"; rng = np.random.default_rng(42); out = []; tr = []
def holm(p):
    o = np.argsort(p); q = np.empty(len(p)); r = 0.
    for i, j in enumerate(o): r = max(r, min(1., (len(p) - i) * p[j])); q[j] = r
    return q
for st, g in E.groupby("set"):
    P = np.array(sorted(g.pat.unique())); C = np.stack([np.bincount(rng.integers(0, len(P), len(P)), minlength=len(P)) for _ in range(NB)]).astype(float)
    for m in ("lost", "any"):
        V, S = {}, {}
        for (sc, d), h in g.groupby(["score", "dose"]):
            v, b = [], []
            for f, x in h.groupby("fold"):
                i = np.searchsorted(P, x.pat); n = np.bincount(i, minlength=len(P)); k = np.bincount(i, x[m].astype(float), len(P)); v.append(x[m].mean()); b.append((C @ k) / (C @ n))
            assert len(v) == len(F), (st, sc, d); V[(sc, d)], S[(sc, d)] = 100 * np.mean(v), 100 * np.mean(b, 0)
        for k in V: out.append(dict(set=st, metric=m, score=k[0], comparison=k[1], value=V[k], lo=np.quantile(S[k], .025), hi=np.quantile(S[k], .975)))
        T = ("TUAR-only", "TUAR-only")
        for sc in ("pathology-aware", "plain"):
            for fam in ([((sc, d), (sc, "0")) for d in DOSE[1:]], [((sc, d), (sc, "100")) for d in DOSE[:-1]], [((sc, "0"), T), ((sc, "100"), T)]):
                L = []
                for a, b in fam: d = S[a] - S[b]; L.append(dict(set=st, metric=m, score=sc, comparison=f"{a[1]} - {b[1]}", value=V[a] - V[b], lo=np.quantile(d, .025), hi=np.quantile(d, .975), p=min(1., max(1 / NB, 2 * min((d <= 0).mean(), (d >= 0).mean())))))
                if fam[0][1] != T:
                    for l, q in zip(L, holm(np.array([l["p"] for l in L]))): l["p_holm"] = q
                out += L
for (sc, f), h in R[R.dose != "TUAR-only"].groupby(["score", "fold"]): tr.append(dict(score=sc, fold=f, **{c: spearmanr(h.dose.astype(int), h[c])[0] for c in ("tuev_complete", "vepi_complete", "tuar_auc", "tuar_clean")}))
D = pd.DataFrame(out); D.to_csv(O / "results" / f"label_dose_statistics.csv", index=False); c = [x for x in R if x not in ("fold", "dose", "score", "w")]; R[c] *= 100
G = R.groupby(["score", "dose"], sort=False); pd.set_option("display.width", 230); pd.set_option("display.max_rows", 400)
txt = "Mean\n" + G.mean(numeric_only=True).drop(columns="fold").round(1).to_string() + "\n\nSD over folds\n" + (G.std(numeric_only=True).drop(columns="fold").round(1).to_string() if len(F) > 1 else "-") + "\n\nSpearman per fold\n" + pd.DataFrame(tr).round(2).to_string(index=False) + "\n\nBootstrap\n" + D[D.metric == "lost"].round(4).to_string(index=False)
(O / "results" / f"label_dose_statistics.txt").write_text(txt, encoding="utf-8"); print(txt)
