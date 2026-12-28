"""35_threshold_calibration.py -- Threshold calibration on n PhysioMotion subjects, from saved predictions (Supplementary Table S11).
Scores are reduced to 4000 quantile bins per model; the threshold is a bin edge (error below 0.03 points)."""
import sys, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H)); import common as K
B = K.BIT; FAM = ["EYEM", "CHEW", "MUSC", "ELEC", "SHIV"]; PMC = ["EYEM", "CHEW", "MUSC", "TONGUE", "SWALLOW", "HEADM"]
JOINT, TONLY = "tuar+tuev_path-neg", "tuar_path-none"; ARCHS = ["cnn", "main", "eegnet", "shallow", "conformer"]; NS = [1, 2, 3, 5, 10, 15]; ND = 1000
has = lambda cov, n: np.any(np.stack([cov[:, B[c]] >= 0.5 for c in n], 1), 1)
rng = np.random.default_rng(42); PERM = np.stack([rng.permutation(30) for _ in range(ND)])      # shared by all models

def one(job):
    arch, model, fold, w = job; cfg = JOINT if model == "joint" else TONLY
    d = H / "runs" / f"{cfg}{'' if arch == 'main' else '_' + arch}_fold{fold}_run1"; z = np.load(d / "test_pm.npz"); v = np.load(d / "val_tuar.npz")
    sc = lambda q: (q["P"][:, 5].astype(np.float32) * (1 - q["P"][:, 6].astype(np.float32)) ** w).astype(np.float64)
    thr0 = float(np.quantile(sc(v)[has(v["cov"], FAM)], 0.2)); s = sc(z); cov = z["cov"]
    art = has(cov, PMC); cl = has(cov, ["BCKG"]) & ((z["union"] & K.ANY_ART) == 0); si = np.unique(z["patient"].astype(str), return_inverse=True)[1]
    ed = np.unique(np.r_[np.quantile(s[art | cl], np.linspace(0, 1, 4001)[1:-1]), thr0]); nb = len(ed) + 1
    bn = np.searchsorted(ed, s, side="right")                                         # s >= ed[j]  <=>  bn >= j + 1
    h = lambda m: np.bincount(si[m] * nb + bn[m], minlength=30 * nb).reshape(30, nb).astype(float)
    ge = lambda x: np.cumsum(x[:, ::-1], 1)[:, ::-1]                                   # units with bin >= j
    A, C = ge(h(art)), ge(h(cl)); j0 = int(np.searchsorted(ed, thr0)) + 1; assert (A[:, 0] > 0).all(), A[:, 0]
    assert abs(A[:, j0].sum() / A[:, 0].sum() - (s >= thr0)[art].mean()) < 1e-12
    out = []
    for n in NS:
        sel = np.zeros((ND, 30)); np.put_along_axis(sel, PERM[:, :n], 1.0, 1); cal, tst = sel @ A, (1 - sel) @ A; tc = (1 - sel) @ C
        ok = cal >= 0.8 * cal[:, :1]; j = ok.shape[1] - 1 - np.argmax(ok[:, ::-1], 1); i = np.arange(ND)   # highest threshold with >= 80 %
        for tag, jj in (("calibrated", j), ("TUAR", np.full(ND, j0))):
            out.append(pd.DataFrame(dict(arch=arch, model=model, fold=fold, n=n, thr=tag, draw=i, sens=tst[i, jj] / tst[:, 0], clean=tc[i, jj] / tc[:, 0])))
    a_, c_ = A.sum(0), C.sum(0); jo = np.flatnonzero(a_ >= .8 * a_[0]).max()
    return pd.concat(out), dict(arch=arch, model=model, fold=fold, sens_tuar=a_[j0] / a_[0], clean_tuar=c_[j0] / c_[0], clean_at80=c_[jo] / c_[0])

if __name__ == "__main__":
    t = time.time(); W = pd.read_csv(H / "results" / "architectures_per_fold.csv").query("cfg == @JOINT and score == 'pathology-aware' and dataset == 'tuar'").set_index(["arch", "fold"]).w
    jobs = [(a, m, f, float(W[(a, f)]) if m == "joint" else 0.0) for a in ARCHS for m in ("joint", "TUAR-only") for f in range(1, 6)]
    with ProcessPoolExecutor(4) as ex: r = list(ex.map(one, jobs))
    X = pd.concat([x[0] for x in r]); F = pd.DataFrame([x[1] for x in r]); F.to_csv(H / "results" / "threshold_calibration_per_fold.csv", index=False)
    ref = pd.read_csv(H / "results" / "physiomotion_external_per_fold.csv").set_index(["arch", "model", "fold"])
    d = max(abs(ref.loc[(q.arch, q.model, q.fold), "pm_sens"] - q.sens_tuar) for q in F.itertuples()); print("largest difference from the published sensitivity:", d); assert d < 1e-9
    X["dev"] = 100 * (X.sens - .8).abs(); X["in5"] = 100. * (X.dev <= 5); X["sens"] *= 100; X["clean"] *= 100
    G = X.groupby(["model", "arch", "thr", "n"]).agg(sens=("sens", "mean"), lo=("sens", lambda x: x.quantile(.025)), hi=("sens", lambda x: x.quantile(.975)), dev=("dev", "mean"), in5=("in5", "mean"), clean=("clean", "mean")).reset_index()
    G.to_csv(H / "results" / "threshold_calibration.csv", index=False)
    M = G.groupby(["model", "thr", "n"]).mean(numeric_only=True); pd.set_option("display.width", 200)
    txt = "Mean over five architectures\n" + M.round(1).to_string() + "\n\nCNN\n" + G[G.arch == "cnn"].round(1).to_string(index=False) + "\n\nAll 30 subjects, five folds\n" + (F.groupby(["model", "arch"]).mean(numeric_only=True).drop(columns="fold") * 100).round(1).to_string()
    (H / "results" / "threshold_calibration.txt").write_text(txt, encoding="utf-8"); print(txt, f"\n{time.time()-t:.0f} s")
