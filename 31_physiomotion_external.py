"""
31_physiomotion_external.py -- external test of artifact detection on PhysioMotion (30 subjects, not used for training, for
the choice of w, or for a threshold).
  MODELS     TUAR-only (plain score) and joint TUAR+TUEV (pathology-aware score, w from validation), five architectures,
             five folds, run 1; energy 30-100 Hz and max |x|; detector of Peh et al. (script 27) when its files exist.
  THRESHOLD  80 % artifact sensitivity on the TUAR validation set of each fold (the threshold that script 21 uses on vEpiSet).
  METRICS    artifact sensitivity, rejected clean units, AUROC artifact against clean; all 30 subjects.
             Sensitivity per PhysioMotion artifact class (descriptive).
  STATS      subject bootstrap, B = 10000, seed 42, one draw for all folds and models; difference joint - TUAR-only,
             Holm over the five architectures within each metric. AUROC replicates from 4000 rank bins.
Needs results/architectures_per_fold.csv (script 12).
OUT results/physiomotion_external{_per_fold,_per_class,}.csv, results/physiomotion_external.txt
RUN python 31_physiomotion_external.py
"""
import sys, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H)); import common as K
B = K.BIT; FAM = ["EYEM", "CHEW", "MUSC", "ELEC", "SHIV"]; PMC = ["EYEM", "CHEW", "MUSC", "TONGUE", "SWALLOW", "HEADM"]
JOINT, TONLY = "tuar+tuev_path-neg", "tuar_path-none"; ARCHS = ["cnn", "main", "eegnet", "shallow", "conformer"]; NBOOT, NBIN = 10000, 4000
has = lambda cov, n: np.any(np.stack([cov[:, B[c]] >= 0.5 for c in n], 1), 1)


def one(job):
    """per-subject counts of one model and fold: sensitivity, rejected clean units, rank histograms, class sensitivity."""
    arch, model, fold, w = job; sfx = "" if arch == "main" else "_" + arch
    if model == "peh":
        d = H / "runs_peh" / f"fold{fold}_run1"; z = np.load(d / "test_pm.npz"); s = z["s"].astype(np.float64); thr = float(np.load(d / "test_vepi.npz")["thr"])
    else:
        cfg = TONLY if model == "TUAR-only" else JOINT
        d = H / "runs" / f"{cfg}{sfx if arch != 'energy' else '_cnn'}_fold{fold}_run1"; z = np.load(d / "test_pm.npz"); v = np.load(d / "val_tuar.npz")
        sc = (lambda q: q[model].astype(np.float64)) if arch == "energy" else (lambda q: (q["P"][:, 5].astype(np.float32) * (1 - q["P"][:, 6].astype(np.float32)) ** w).astype(np.float64))
        thr = float(np.quantile(sc(v)[has(v["cov"], FAM)], 0.2)); s = sc(z)
    cov = z["cov"]; art = has(cov, PMC); cl = has(cov, ["BCKG"]) & ((z["union"] & K.ANY_ART) == 0)
    sub, si = np.unique(z["patient"].astype(str), return_inverse=True); ns = len(sub); assert ns == 30
    rej = s >= thr; keep = art | cl; edges = np.unique(np.quantile(s[keep], np.linspace(0, 1, NBIN + 1)[1:-1])); bn = np.searchsorted(edges, s, side="right"); nb = len(edges) + 1
    hist = lambda m: np.bincount(si[m] * nb + bn[m], minlength=ns * nb).reshape(ns, nb).astype(np.float32)
    r = dict(arch=arch, model=model, fold=fold, w=w, thr=thr)
    for tag, q in (("pm", np.ones(ns, bool)),):
        u = q[si]; r.update({f"{tag}_sens": rej[art & u].mean(), f"{tag}_clean": rej[cl & u].mean(),
                             f"{tag}_auc": roc_auc_score(np.r_[np.ones((art & u).sum()), np.zeros((cl & u).sum())], np.r_[s[art & u], s[cl & u]])})
    cls = {c: (rej[has(cov, [c])].mean(), int(has(cov, [c]).sum())) for c in PMC}
    cnt = {m: (np.bincount(si[k], rej[k].astype(float), ns), np.bincount(si[k], minlength=ns).astype(float)) for m, k in (("sens", art), ("clean", cl))}
    return r, cls, cnt, hist(art), hist(cl), sub


if __name__ == "__main__":
    t0 = time.time(); W = pd.read_csv(H / "results" / "architectures_per_fold.csv").query("cfg == @JOINT and score == 'pathology-aware' and dataset == 'pm'").set_index(["arch", "fold"]).w
    jobs = [(a, m, f, float(W[(a, f)]) if m == "joint" else 0.0) for a in ARCHS for m in ("joint", "TUAR-only") for f in range(1, 6)]
    jobs += [("energy", e, f, np.nan) for e in ("hf", "maxabs") for f in range(1, 6)]
    if all((H / "runs_peh" / f"fold{f}_run1" / "test_pm.npz").exists() and len(np.load(H / "runs_peh" / f"fold{f}_run1" / "test_pm.npz")["s"]) > 4e6 for f in range(1, 6)):
        jobs += [("peh", "peh", f, np.nan) for f in range(1, 6)]
    else: print("Peh et al.: files with 30 subjects not found, left out")
    with ProcessPoolExecutor(5) as ex: res = list(ex.map(one, jobs))
    print("scored", len(res), f"{time.time()-t0:.0f} s", flush=True)
    R = pd.DataFrame([r[0] for r in res]); R.to_csv(H / "results" / "physiomotion_external_per_fold.csv", index=False)
    pd.DataFrame([dict(arch=r[0]["arch"], model=r[0]["model"], fold=r[0]["fold"], cls=c, sens=v, n_units=n) for r in res for c, (v, n) in r[1].items()]) \
        .groupby(["arch", "model", "cls"], sort=False).agg(sens=("sens", "mean"), n_units=("n_units", "first")).reset_index().to_csv(H / "results" / "physiomotion_external_per_class.csv", index=False)
    sub = res[0][5]; rng = np.random.default_rng(42); out = []; D = {}

    def draws(ix): return np.stack([np.bincount(ix[rng.integers(0, len(ix), len(ix))], minlength=len(sub)) for _ in range(NBOOT)]).astype(np.float32)
    SETS = {"pm": draws(np.arange(30))}
    for tag, C in SETS.items():
        for r, _, cnt, ha, hc, _ in res:
            k = (tag, r["arch"], r["model"])
            for m in ("sens", "clean"): D.setdefault((*k, m), []).append((C @ cnt[m][0]) / (C @ cnt[m][1]))
            a, c = C @ ha, C @ hc; cc = np.cumsum(c, 1); D.setdefault((*k, "auc"), []).append((a * (cc - c / 2)).sum(1) / (a.sum(1) * cc[:, -1]))
    D = {k: np.mean(v, 0) for k, v in D.items()}; G = R.groupby(["arch", "model"]).mean(numeric_only=True)
    for (tag, a, mo, m), d in D.items(): out.append(dict(set=tag, metric=m, arch=a, model=mo, value=G.loc[(a, mo), f"{tag}_{m}"], ci_lo=np.quantile(d, .025), ci_hi=np.quantile(d, .975)))
    for tag in SETS:
        for m in ("sens", "clean", "auc"):
            L = []
            for a in ARCHS:
                d = D[(tag, a, "joint", m)] - D[(tag, a, "TUAR-only", m)]
                L.append(dict(set=tag, metric=m, arch=a, model="DIFF joint - TUAR-only", value=G.loc[(a, "joint"), f"{tag}_{m}"] - G.loc[(a, "TUAR-only"), f"{tag}_{m}"],
                              ci_lo=np.quantile(d, .025), ci_hi=np.quantile(d, .975), p_boot=min(1., max(1 / NBOOT, 2 * min((d <= 0).mean(), (d >= 0).mean())))))
            run = 0.
            for i, j in enumerate(np.argsort([x["p_boot"] for x in L])): run = max(run, min(1., (5 - i) * L[j]["p_boot"])); L[j]["p_holm"] = run
            out += L
    O = pd.DataFrame(out); O.to_csv(H / "results" / "physiomotion_external.csv", index=False)
    pd.set_option("display.width", 220); pd.set_option("display.max_rows", 500)
    txt = "Means over five folds\n" + G.drop(columns=["fold"]).round(3).to_string() + "\n\nSD over folds\n" + R.groupby(["arch", "model"]).std(numeric_only=True).drop(columns=["fold"]).round(3).to_string() + \
          "\n\nDifferences\n" + O[O.model.str.startswith("DIFF")].round(4).to_string(index=False)
    (H / "results" / "physiomotion_external.txt").write_text(txt, encoding="utf-8"); print(txt, f"\n{time.time()-t0:.0f} s")
