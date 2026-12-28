"""46_robustness_checks.py -- Two checks on saved predictions (no training): joint detectors against the energy 30-100 Hz baseline on vEpiSet
(Supplementary Section S6), and the exponent w selected again without the validation patients of whom a recording occurs in the training
data (Supplementary Section S1). CI: patient bootstrap, 10000 draws, seed 42.
OUT  results/vepiset_joint_vs_energy.csv, results/w_without_shared_recordings.csv"""
import re, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H)); import common as K, partition as PS
B = K.BIT; ARCH = ["cnn", "main", "eegnet", "shallow", "conformer"]; FOLDS = range(1, 6); T0, JOINT = "tuar_path-none", "tuar+tuev_path-neg"; FAM = ["EYEM", "CHEW", "MUSC", "ELEC", "SHIV"]
W = pd.read_csv(H / "results/architectures_per_fold.csv").query("cfg == 'tuar+tuev_path-neg' and dataset == 'tuev' and score == 'pathology-aware'").set_index(["arch", "fold"]).w
run = lambda cfg, a, f: H / "runs" / f"{cfg}{'' if a == 'main' else '_' + a}_fold{f}_run1"
score = lambda P, w: P[:, 5].astype(np.float32) * (1 - P[:, 6].astype(np.float32)) ** w
src = lambda f, end: (lambda t: t[: t.index(end)])((H / f).read_text(encoding="utf-8"))
def loadV():
    c = "\n".join(l for l in src("21_vepiset_external.py", "rows, per, reg_rows").splitlines() if not re.match(r"\s*(EV\.drop\(|\(H / \"results\" / \"vepiset_events.txt\"\))", l))
    sys.argv = ["21", "--archs", "cnn", "--folds", "1"]; V = dict(__name__="v", __file__=str(H / "x.py")); exec(c, V); return V

V = loadV(); EV, U, NO = V["EV"], V["U"], V["NORMAL"]; T = []
pats = np.array(sorted(EV.rec.unique())); ix = np.searchsorted(pats, EV.rec.values.astype(str)); n = len(pats); r = np.random.default_rng(42); C = np.stack([np.bincount(r.integers(0, n, n), minlength=n) for _ in range(10000)]).astype(float); ct = C @ np.bincount(ix, minlength=n)
bt = lambda l: 100 * (C @ np.bincount(ix, l.astype(float), n)) / ct
for a in ARCH:
    o = {k: [] for k in ("e", "j", "jv", "ea", "ja", "jva")}
    for f in FOLDS:
        d = run(JOINT, a, f); w = float(W[(a, f)]); s = score(np.load(d / "test_vepi.npz")["P"], w); te = V["tuar_val_threshold"](d, "hf"); e = V["outcomes"](U["hf"], te); vol = (U["hf"][NO] >= te).mean()
        for k, x in (("e", e), ("j", V["outcomes"](s, V["tuar_val_threshold"](d, w))), ("jv", V["outcomes"](s, float(np.quantile(s[NO], 1 - vol))))): o[k].append(x[2]); o[k + "a"].append(x[3])
    P = {k: np.mean([100 * x.mean() for x in v]) for k, v in o.items()}; X = {k: np.mean([bt(x) for x in v], 0) for k, v in o.items()}
    for x, y, name in (("j", "e", "complete"), ("jv", "e", "complete, equal volume"), ("ja", "ea", "any-channel"), ("jva", "ea", "any-channel, equal volume")):
        T.append(dict(arch=a, measure=name, joint=P[x], energy=P[y], diff=P[x] - P[y], lo=np.quantile(X[x] - X[y], .025), hi=np.quantile(X[x] - X[y], .975)))
T = pd.DataFrame(T); T.to_csv(H / "results" / "vepiset_joint_vs_energy.csv", index=False); print(T.round(1).to_string(index=False), flush=True)

# w selected again without the validation patients of whom a recording occurs in the training data (results/shared_recordings.csv)
S = {k: v for k, v in PS.splits(1, exclude=False).items() if v[0] == "tuev"}; Q = pd.read_csv(H / "results" / "shared_recordings.csv"); tr = Q[Q.tuev_file.str.startswith("train_")]
BAD_T = set(tr.recording[tr.corpus == "tuar"].str.split("_").str[0])                                                 # TUAR patients with a recording in the TUEV training partition
BAD_E = {S[f][1] for f in tr.tuev_file[tr.corpus == "tuar"] if S[f][2] == "val"}                                        # TUEV validation patients with a TUAR recording
for a, b in zip(tr.tuev_file[tr.corpus == "tuev"], tr.recording[tr.corpus == "tuev"]):
    if {S[a][2], S[b][2]} == {"train", "val"}: BAD_E |= {S[k][1] for k in (a, b) if S[k][2] == "val"}                  # repeated pair divided between training and validation
print("validation patients left out: TUEV", len(BAD_E), "| TUAR candidates", len(BAD_T))
rec, b = {}, {}; E = dict(__name__="e", __file__=str(H / "x.py")); exec(src("14_event_bootstrap.py", "def models(fold)"), E); rec, b = E["unit_index"]("tuev", 1)
hs = lambda c, n: np.any(np.stack([c[:, B[x]] >= .5 for x in n], 1), 1)
def auc(s, p, n): a = np.sort(s[n]); return ((np.searchsorted(a, s[p], "left") + np.searchsorted(a, s[p], "right")) / 2).mean() / len(a)
def sel(j):
    a, f = j; D = {}; w = []
    for ds in ("tuar", "tuev"):
        z = np.load(run(JOINT, a, f) / f"val_{ds}.npz"); c, u, p = z["cov"].astype(np.float32), z["union"], z["patient"].astype(str)
        if ds == "tuar": m = hs(c, FAM), (u & (K.ANY_ART | K.ANY_PATH)) == 0, hs(c, ["SEIZ"]) & ((u & K.ANY_ART) == 0); drop = np.isin(p, list(BAD_T))
        else: m = hs(c, ["EYEM", "ARTF"]) & ((u & K.ANY_PATH) == 0), hs(c, ["BCKG"]) & ((u & (K.ANY_ART | K.ANY_PATH)) == 0), hs(c, ["SPSW", "GPED", "PLED"]) & ((u & K.ANY_ART) == 0); drop = np.isin(p, list(BAD_E))
        assert drop.any(), ds; D[ds] = (z["P"], *m, drop)
    for clean in (False, True):
        J = {}
        for v in (0, .25, .5, 1, 2):
            a1, a2 = [], []
            for P, A, Cc, Pp, drop in D.values():
                k = ~drop if clean else np.ones(len(P), bool); s = score(P, v); a1.append(auc(s, A & k, Cc & k))
                if (Pp & k).any(): a2.append(auc(s, A & k, Pp & k))
            J[v] = .5 * np.mean(a1) + .5 * np.mean(a2)
        w.append(max(J, key=J.get))
    z = np.load(run(JOINT, a, f) / "test_tuev.npz"); art, p = E["sets"]("tuev", z["cov"].astype(np.float32), z["union"]); g = pd.DataFrame(dict(r=rec[p], t=PS.link_onsets(rec[p], b[p]))).groupby(["r", "t"]).ngroup().values; x = []
    for v in w: s = score(z["P"], v); x.append(100 * (np.bincount(g, s[p] >= np.quantile(s[art], .2)) == np.bincount(g)).mean())
    assert w[0] == W[(a, f)], (a, f, w)
    return a, f, *w, *x
with ThreadPoolExecutor(4) as ex: R = pd.DataFrame(ex.map(sel, [(a, f) for a in ARCH for f in FOLDS]), columns=["arch", "fold", "w", "w_without_shared", "tuev_complete", "tuev_complete_without_shared"])
R.to_csv(H / "results" / "w_without_shared_recordings.csv", index=False); print("w changed in", (R.w != R.w_without_shared).sum(), "of 25"); print(R.groupby("arch")[["tuev_complete", "tuev_complete_without_shared"]].mean().round(2))
