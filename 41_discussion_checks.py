"""
41_discussion_checks.py -- Checks behind the Discussion. Stored predictions only; no network is trained.
A  PhysioMotion: AUROC of each movement against clean units after the steps TUAR-only, second corpus with pathology masked,
   pathology labels (plain score), and chosen exponent; subject bootstrap.
B  vEpiSet: rejection against amplitude (maximum absolute amplitude of a unit) at the threshold of the TUAR validation set, and
   clean TUAR test units weighted to the amplitude distribution of vEpiSet.
C  vEpiSet: plain and chosen score at an equal rejection of units without discharges; patient bootstrap.
D  TUEV: threshold set on the artifact units of one half of the file clusters and applied to the discharges of the other half
   (200 random splits), and the frozen threshold of the TUAR validation set with patient and hierarchical bootstrap.
CI       B = 10000, seed 42, not adjusted for multiple comparisons.
OUT      results/discussion_checks.csv
RUN      python 41_discussion_checks.py         (after scripts 12, 14, 21, and 31)
"""
import re, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H)); import common as K, partition as PS
B, NB, HB = K.BIT, 10000, 512; ARCH = ["cnn", "main", "eegnet", "shallow", "conformer"]; FOLDS = range(1, 6)
FAM = ["EYEM", "CHEW", "MUSC", "ELEC", "SHIV"]; PMC = ["EYEM", "CHEW", "MUSC", "TONGUE", "SWALLOW", "HEADM"]
T0, MASK, JOINT = "tuar_path-none", "tuar+tuev_path-none", "tuar+tuev_path-neg"
src = lambda f, end: (lambda t: t[: t.index(end)])((H / f).read_text(encoding="utf-8"))
E = dict(__name__="e", __file__=str(H / "x.py")); exec(src("14_event_bootstrap.py", "def models(fold)"), E)
c = "\n".join(l for l in src("21_vepiset_external.py", "rows, per, reg_rows").splitlines()
              if not re.match(r"\s*(EV\.drop\(|\(H / \"results\" / \"vepiset_events.txt\"\))", l)); assert "to_csv" not in c      # no writing
sys.argv = ["21", "--archs", "cnn", "--folds", "1"]; V = dict(__name__="v", __file__=str(H / "x.py")); exec(c, V)
W = pd.read_csv(H / "results" / "architectures_per_fold.csv").query("cfg == 'tuar+tuev_path-neg' and dataset == 'tuev' and score == 'pathology-aware'").set_index(["arch", "fold"]).w
run = lambda cfg, a, f: H / "runs" / f"{cfg}{'' if a == 'main' else '_' + a}_fold{f}_run1"
score = lambda P, w: P[:, 5].astype(np.float32) * (1 - P[:, 6].astype(np.float32)) ** w
cover = lambda cov, L: np.any(np.stack([cov[:, B[x]] >= 0.5 for x in L], 1), 1)
OUT = []; put = lambda part, a, what, value, d=None: OUT.append(dict(part=part, arch=a, measure=what, value=value, lo=np.nan if d is None else np.quantile(d, 0.025), hi=np.nan if d is None else np.quantile(d, 0.975)))
def draws(n, nb=NB): r = np.random.default_rng(42); return np.stack([np.bincount(r.integers(0, n, n), minlength=n) for _ in range(nb)]).astype(float)

# ---------------------------------------------------------------- A
z = np.load(run(T0, "cnn", 1) / "test_pm.npz"); SUB, si = np.unique(z["patient"].astype(str), return_inverse=True); n = len(SUB); D = draws(n)
G = {"all": cover(z["cov"], PMC), "eye": cover(z["cov"], ["EYEM"]), "head": cover(z["cov"], ["HEADM"])}; CL = cover(z["cov"], ["BCKG"]) & ((z["union"] & K.ANY_ART) == 0); del z
def auc(ha, hc): cs = np.cumsum(hc, -1); return ((cs - hc / 2) * ha).sum(-1) / (ha.sum(-1) * hc.sum(-1))
def pm(j):
    a, step, cfg, f = j; s = score(np.load(run(cfg, a, f) / "test_pm.npz")["P"], float(W[(a, f)]) if step == "chosen" else 0.0)
    b = np.searchsorted(np.quantile(s[::37], np.linspace(0, 1, HB + 1)[1:-1]), s, side="right"); h = lambda m: np.bincount(si[m] * HB + b[m], minlength=n * HB).reshape(n, HB).astype(float)
    hc = h(CL); r = {}
    for g, m in G.items(): ha = h(m); r[g] = (auc(ha.sum(0), hc.sum(0)), auc(D @ ha, D @ hc))
    return j, r
STEPS = [("tuar", T0), ("masked", MASK), ("plain", JOINT), ("chosen", JOINT)]
J = [(a, s, cfg, f) for a in ARCH for s, cfg in STEPS for f in FOLDS if s != "masked" or a in ("cnn", "main")]
with ThreadPoolExecutor(4) as ex: R = {(j[0], j[1], j[3]): r for j, r in ex.map(pm, J)}
for a in ARCH:
    get = lambda s, g, i: np.mean([R[(a, s, f)][g][i] for f in FOLDS], 0)
    for x, y in [("tuar", "masked"), ("masked", "plain"), ("tuar", "plain"), ("plain", "chosen"), ("tuar", "chosen")]:
        if "masked" in (x, y) and a not in ("cnn", "main"): continue
        for g in G: put("A PhysioMotion AUROC", a, f"{g}: {x} -> {y}", get(y, g, 0) - get(x, g, 0), get(y, g, 1) - get(x, g, 1))
del R, D

# ---------------------------------------------------------------- B, C
U, EV, NO = V["U"], V["EV"], V["NORMAL"]; edges = np.array([0, 10, 20, 30, 40, 60, 80, 120, 200, 1e9]); nb = len(edges) - 1; mb = np.digitize(U["maxabs"], edges) - 1; q0 = np.bincount(mb[NO], minlength=nb) / NO.sum()
amp = pd.Series(U["maxabs"][V["PATH_IDX"]]).groupby(V["PATH_EV"]).median().values; gen = EV.region.astype(str).str.startswith("gen").values
put("B amplitude", "", "median amplitude, focal events", np.median(amp[~gen])); put("B amplitude", "", "median amplitude, generalized events", np.median(amp[gen]))
pats = np.array(sorted(EV.rec.unique())); ix = np.searchsorted(pats, EV.rec.values.astype(str)); C = draws(len(pats)); ct = C @ np.bincount(ix, minlength=len(pats)); bt = lambda L: 100 * np.mean([(C @ np.bincount(ix, l.astype(float), len(pats))) / ct for l in L], 0)
def vepi(j):
    a, f = j; o = {}
    for m, cfg in (("TUAR-only", T0), ("joint", JOINT)):
        d = run(cfg, a, f); w = float(W[(a, f)]) if m == "joint" else 0.0; thr = V["tuar_val_threshold"](d, w); P = np.load(d / "test_vepi.npz")["P"]; rej, _, lost, _ = V["outcomes"](score(P, w), thr)
        t = np.load(d / "test_tuar.npz"); cl = (t["union"] & (K.ANY_ART | K.ANY_PATH)) == 0; rt = score(t["P"], w)[cl] >= thr; bb = np.digitize(t["maxabs"][cl], edges) - 1
        rate = np.bincount(bb, rt, nb) / np.maximum(np.bincount(bb, minlength=nb), 1)
        o[m] = dict(low=rej[NO & (U["maxabs"] < 20)].mean(), high=rej[NO & (U["maxabs"] >= 120)].mean(), vepi=rej[NO].mean(), tuar=rt.mean(), std=(rate * q0).sum(), lost=np.median(amp[lost]), kept=np.median(amp[~lost]))
        if m == "TUAR-only": o["base"] = lost; vol = rej[NO].mean()
        else:
            for k, ww in (("plain", 0.0), ("chosen", w)): s = score(P, ww); o[k] = V["outcomes"](s, float(np.quantile(s[NO], 1 - vol)))[2]
    return j, o
with ThreadPoolExecutor(3) as ex: O = dict(ex.map(vepi, [(a, f) for a in ARCH for f in FOLDS]))
TXT = dict(low="units without discharges under 20 uV rejected (%)", high="units without discharges of 120 uV or more rejected (%)", vepi="units without discharges rejected (%)", tuar="clean TUAR units rejected (%)", std="clean TUAR units rejected, vEpiSet amplitudes (%)", lost="median amplitude of rejected events", kept="median amplitude of kept events")
for a in ARCH:
    for m in ("TUAR-only", "joint"):
        for k, t in TXT.items(): put("B amplitude", a, f"{m}: {t}", (1 if k in ("lost", "kept") else 100) * np.mean([O[(a, f)][m][k] for f in FOLDS]))
    L = {k: [O[(a, f)][k] for f in FOLDS] for k in ("base", "plain", "chosen")}; M = {k: 100 * np.mean([x.mean() for x in v]) for k, v in L.items()}; X = {k: bt(v) for k, v in L.items()}
    for x, y in (("base", "plain"), ("base", "chosen"), ("plain", "chosen")): put("C vEpiSet complete rejection, equal volume", a, f"{x} -> {y}", M[y] - M[x], X[y] - X[x])

# ---------------------------------------------------------------- D
def tuev(f):
    rec, b = E["unit_index"]("tuev", f); o = {}
    for a in ARCH:
        for m, cfg in (("t", T0), ("j", JOINT)):
            d = run(cfg, a, f); w = float(W[(a, f)]) if m == "j" else 0.0; t = np.load(d / "test_tuev.npz"); s = score(t["P"], w); art, path = E["sets"]("tuev", t["cov"].astype(np.float32), t["union"]); p = t["patient"].astype(str)
            v = np.load(d / "val_tuar.npz"); tv = np.quantile(score(v["P"], w).astype(np.float64)[cover(v["cov"].astype(np.float32), FAM)], 0.2)
            g = pd.DataFrame(dict(r=rec[path], t=PS.link_onsets(rec[path], b[path]), s=s[path], p=p[path])).groupby(["r", "t"]).agg(p=("p", "first"), mn=("s", "min")); o[(a, m, f)] = (s[art], p[art], g.mn.values, g.p.values, tv)
    return o
Q = {}
with ThreadPoolExecutor(3) as ex: [Q.update(o) for o in ex.map(tuev, FOLDS)]
sa, pa, mn, pe, _ = Q[("cnn", "t", 1)]; allp = np.array(sorted(set(pa) | set(pe))); evp = np.array(sorted(set(pe))); C = draws(len(evp)); rng = np.random.default_rng(42)
half = [rng.permutation(len(allp)) < len(allp) // 2 for _ in range(200)]; FD = np.random.default_rng(43).integers(0, 5, (NB, 5))
for a in ARCH:
    S = {}
    for m in "tj":
        cr, sn, bs, vl = [], [], [], []
        for f in FOLDS:
            sa, pa, mn, pe, tv = Q[(a, m, f)]; ia, ie, i2 = np.searchsorted(allp, pa), np.searchsorted(allp, pe), np.searchsorted(evp, pe)
            cr.append([(mn[~h[ie]] >= np.quantile(sa[h[ia]], 0.2)).mean() for q in half for h in (q, ~q)]); l = (mn >= tv).astype(float); vl.append(l.mean()); sn.append((sa >= tv).mean())
            bs.append((C @ np.bincount(i2, l, len(evp))) / (C @ np.bincount(i2, minlength=len(evp))))
        S[m] = (np.mean(cr, 0) * 100, np.array(bs) * 100, 100 * np.mean(vl), 100 * np.mean(sn))
    put("D TUEV threshold", a, "separate recordings: TUAR-only", S["t"][0].mean()); put("D TUEV threshold", a, "separate recordings: joint", S["j"][0].mean())
    d = S["t"][0] - S["j"][0]; put("D TUEV threshold", a, "separate recordings: reduction (interval: splits)", d.mean(), d); put("D TUEV threshold", a, "separate recordings: share of splits with a reduction (%)", 100 * (d > 0).mean())
    e = S["t"][1] - S["j"][1]; r = S["t"][2] - S["j"][2]; put("D TUEV threshold", a, "TUAR validation threshold: reduction, patient bootstrap", r, e.mean(0)); put("D TUEV threshold", a, "TUAR validation threshold: reduction, hierarchical bootstrap", r, e[FD.T, np.arange(NB)].mean(0))
    put("D TUEV threshold", a, "TUAR validation threshold: artifact sensitivity, TUAR-only", S["t"][3]); put("D TUEV threshold", a, "TUAR validation threshold: artifact sensitivity, joint", S["j"][3])
OUT = pd.DataFrame(OUT); OUT.to_csv(H / "results" / "discussion_checks.csv", index=False); print(OUT.round(4).to_string())
