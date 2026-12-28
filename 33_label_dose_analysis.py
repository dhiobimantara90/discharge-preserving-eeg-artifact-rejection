"""33_label_dose_analysis.py -- Rejection of discharges by the label-dose models of 32_label_dose_train.py, with the definitions of
scripts 06, 14, and 21 (their code is executed, not copied). Dose 100 = joint CNN of step 4, 'TUAR-only' = TUAR-only CNN of step 4.
OUT  results/label_dose_fold<f>.csv/.txt, results/label_dose_events_fold<f>.csv.gz
RUN  python 33_label_dose_analysis.py 1   (one call per fold; after step 9)"""
import re, sys, types
from pathlib import Path
import numpy as np, pandas as pd, torch
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H)); import common as K, partition as PS
FOLDS = [int(f) for f in sys.argv[1].split(",")]; D = H / "runs"; J = "tuar+tuev_path-neg_cnn"
def src(name, stop): t = (H / name).read_text(encoding="utf-8"); return t[: t.index(stop)]
S06 = dict(__name__="s06", __file__=str(H / "x.py")); exec(src("06_pathology_aware_score.py", "def work(d)"), S06)
S14 = dict(__name__="s14", __file__=str(H / "x.py")); exec(src("14_event_bootstrap.py", "def models(fold)"), S14)
c21 = src("21_vepiset_external.py", "rows, per, reg_rows"); c21 = "\n".join(l for l in c21.splitlines() if not re.match(r"\s*(EV\.drop\(|\(H / \"results\" / \"vepiset_events.txt\"\))", l))   # no writing
assert "write_text" not in c21 and "to_csv" not in c21
sys.argv = ["21", "--archs", "cnn", "--folds", "1"]; S21 = dict(__name__="s21", __file__=str(H / "x.py")); exec(c21, S21)
auc, load, score, sets, WS = (S06[k] for k in ("auc", "load", "score", "sets", "WS")); rows = []; EVT = []
for fold in FOLDS:
    rec, b = S14["unit_index"]("tuev", fold)
    M = [(d, D / f"dose{d:03d}_{J}_fold{fold}_run1") for d in (0, 10, 25, 50)] + [(100, H / "runs" / f"{J}_fold{fold}_run1"), ("TUAR-only", H / "runs" / f"tuar_path-none_cnn_fold{fold}_run1")]
    for dose, d in M:
        if not (d / "metrics.csv").exists(): print("missing", d.name); continue
        w_sel = 0.0
        if dose != "TUAR-only":
            Jw = {}
            V = {ds: load(d / f"val_{ds}.npz") for ds in ("tuar", "tuev")}; Q = {ds: sets(ds, v[1], v[2]) for ds, v in V.items()}
            for w in WS: Jw[w] = .5 * np.mean([auc(score(V[x][0], w), *Q[x][:2]) for x in V]) + .5 * np.mean([auc(score(V[x][0], w), Q[x][0], Q[x][2]) for x in V])
            w_sel = max(Jw, key=Jw.get)
        fz = d / "test_vepi.npz"
        if not fz.exists():
            m = S21["build"]("cnn"); m.load_state_dict(torch.load(d / "model.pt", map_location="cuda", weights_only=True)); m.eval()
            P = np.concatenate([S21["predict"](m, S21["SIG"][k])[0] for k in S21["RECS"]]).astype(np.float16); np.savez_compressed(fz, P=P)
        Pv = np.load(fz)["P"].astype(np.float32); T = {ds: load(d / f"test_{ds}.npz") for ds in ("tuar", "tuev")}
        for tag, w in (("plain", 0.0), ("pathology-aware", w_sel)):
            if dose == "TUAR-only" and tag == "pathology-aware": continue
            r = dict(fold=fold, dose=dose, score=tag, w=w)
            P, cov, U, _ = T["tuar"]; a, c, p = sets("tuar", cov, U); s = score(P, w); r.update(tuar_auc=auc(s, a, c), tuar_clean=(s[c] >= np.quantile(s[a], .2)).mean())
            P, cov, U, z = T["tuev"]; a, c, p = sets("tuev", cov, U); s = score(P, w); rej = s >= np.quantile(s[a], .2); assert len(s) == len(rec)
            r.update(tuev_auc=auc(s, a, c), tuev_unit=rej[p].mean())
            g = pd.DataFrame(dict(rec=rec[p], t=PS.link_onsets(rec[p], b[p]), rej=rej[p], pat=z["patient"][p])).groupby(["rec", "t"]).agg(pat=("pat", "first"), lost=("rej", "all"), any=("rej", "any"))
            r.update(tuev_complete=g.lost.mean(), tuev_any=g["any"].mean()); EVT.append(g.reset_index().assign(set="tuev", fold=fold, dose=str(dose), score=tag))
            s = score(Pv, w); thr = S21["tuar_val_threshold"](d, w); rj, pr, lost, touched = S21["outcomes"](s, thr)
            r.update(vepi_complete=lost.mean(), vepi_any=touched.mean(), vepi_normal=rj[S21["NORMAL"]].mean())
            EVT.append(pd.DataFrame(dict(rec=S21["EV"].rec, t=S21["EV"].sec, pat=S21["EV"].rec, lost=lost, any=touched)).assign(set="vepi", fold=fold, dose=str(dose), score=tag)); rows.append(r)
R = pd.DataFrame(rows); t = "fold" + "".join(map(str, FOLDS)); R.to_csv(H / "results" / f"label_dose_{t}.csv", index=False); pd.concat(EVT).to_csv(H / "results" / f"label_dose_events_{t}.csv.gz", index=False)
# check against the published values of the same folds
A = pd.read_csv(H / "results" / "vepiset_per_fold.csv").query("arch == 'cnn' and threshold == 'val'").set_index(["model", "fold"])
for q in R.itertuples():
    if (q.dose == 100 and q.score == "pathology-aware") or q.dose == "TUAR-only":
        e = abs(A.loc[("joint" if q.dose == 100 else "TUAR-only", q.fold), "complete"] - q.vepi_complete); print(f"check fold {q.fold} {q.dose}: |difference from published vEpiSet value| = {e:.2e}"); assert e < 1e-6
c = [x for x in R if x not in ("fold", "dose", "score", "w")]; R[c] *= 100; pd.set_option("display.width", 230)
txt = R.groupby(["score", "dose"], sort=False).mean(numeric_only=True).drop(columns="fold").round(1).to_string(); (H / "results" / f"label_dose_{t}.txt").write_text(txt, encoding="utf-8"); print(txt)
