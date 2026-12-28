"""
43_detector_pair.py -- Detector pair (TUAR-only network and separate discharge detector) against joint training (Table 6, Tables S14 and S15). Rule in 42_detector_pair_predictions.py.
CI: patient or cluster bootstrap, B = 10000, seed 42; Holm over the five architectures.
--w W: the same weight W in every fold (sensitivity analysis added after the result of the fixed rule was known).
OUT  results/detector_pair.csv, results/detector_pair_per_fold.csv
"""
import re, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd, h5py
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H)); import common as K, partition as PS
FW = float(sys.argv[sys.argv.index("--w") + 1]) if "--w" in sys.argv else None; TAG = "" if FW is None else f"_w{FW:g}"
B, NBT = K.BIT, 10000; ARCH = ["cnn", "main", "eegnet", "shallow", "conformer"]; FOLDS = range(1, 6); WS = [0, .25, .5, 1, 2]; FAM = ["EYEM", "CHEW", "MUSC", "ELEC", "SHIV"]; PMC = ["EYEM", "CHEW", "MUSC", "TONGUE", "SWALLOW", "HEADM"]
T0, JOINT = "tuar_path-none", "tuar+tuev_path-neg"; run = lambda c, a, f: H / "runs" / f"{c}{'' if a == 'main' else '_' + a}_fold{f}_run1"
src = lambda f, end: (lambda t: t[: t.index(end)])((H / f).read_text(encoding="utf-8"))
E = dict(__name__="e", __file__=str(H / "x.py")); exec(src("14_event_bootstrap.py", "def models(fold)"), E)
c = "\n".join(l for l in src("21_vepiset_external.py", "rows, per, reg_rows").splitlines() if not re.match(r"\s*(EV\.drop\(|\(H / \"results\" / \"vepiset_events.txt\"\))", l)); assert "to_csv" not in c
sys.argv = ["21", "--archs", "cnn", "--folds", "1"]; V = dict(__name__="v", __file__=str(H / "x.py")); exec(c, V); EV, NO = V["EV"], V["NORMAL"]
VI = dict(__name__="e", __file__=str(H / "x.py")); exec(src("14_event_bootstrap.py", "def models(fold)").replace('!= "test"', '!= "val"'), VI)          # order of the validation units
W = pd.read_csv(H / "results/architectures_per_fold.csv").query("cfg == 'tuar+tuev_path-neg' and dataset == 'tuev' and score == 'pathology-aware'").set_index(["arch", "fold"]).w
D = {d: dict(np.load(H / "pair_cache" / f"D_{d}.npz")) for d in ("vepi", "tuev", "tuar", "pm")}; sig = lambda x: 1 / (1 + np.exp(-x))
def pd_units(ds, rec, b):
    o = np.empty(len(rec), np.float32)
    ch = np.flatnonzero(np.r_[True, rec[1:] != rec[:-1]]); en = np.r_[ch[1:], len(rec)]
    for i, j in zip(ch, en):
        x = D[ds][str(rec[i])]
        if ds == "tuev": q = np.searchsorted(x[0], b[i:j]); assert (x[0][q] == b[i:j]).all(); o[i:j] = x[1][q]
        else: o[i:j] = x[b[i:j] // 10]
    return sig(o)
hs = lambda c, n: np.any(np.stack([c[:, B[x]] >= .5 for x in n], 1), 1)
def S3(ds, z):
    c, u = z["cov"].astype(np.float32), z["union"]
    if ds == "tuar": return hs(c, FAM), (u & (K.ANY_ART | K.ANY_PATH)) == 0, hs(c, ["SEIZ"]) & ((u & K.ANY_ART) == 0)
    if ds == "tuev": return hs(c, ["EYEM", "ARTF"]) & ((u & K.ANY_PATH) == 0), hs(c, ["BCKG"]) & ((u & (K.ANY_ART | K.ANY_PATH)) == 0), hs(c, ["SPSW", "GPED", "PLED"]) & ((u & K.ANY_ART) == 0)
    return hs(c, PMC), hs(c, ["BCKG"]) & ((u & K.ANY_ART) == 0), np.zeros(len(u), bool)
def auc(s, p, n): a = np.sort(s[n]); return ((np.searchsorted(a, s[p], "left") + np.searchsorted(a, s[p], "right")) / 2).mean() / len(a)
js = lambda P, w: P[:, 5].astype(np.float32) * (1 - P[:, 6].astype(np.float32)) ** w
U = V["U"]
DV = np.empty(len(U["rec"]), np.float32)
for i, k in enumerate(V["RECS"]): m = U["rec"] == i; DV[m] = sig(D["vepi"][k][U["sec"][m]])
def fold(f):
    I = {d: E["unit_index"](d, f) for d in ("tuar", "tuev")}; J = {d: VI["unit_index"](d, f) for d in ("tuar", "tuev")}; out = {}; rows = []
    z = {d: np.load(run(T0, "cnn", f) / f"test_{d}.npz") for d in ("tuar", "tuev", "pm")}; z = {d: {k: x[k] for k in ("cov", "union", "patient")} for d, x in z.items()}
    k_, t_ = [], []                                                                                                                              # PhysioMotion units: all whole ten-second segments
    with h5py.File(H / "cache/pm.h5", "r") as h:
        for k in h:
            n = min(h[k]["lab"].shape[1], h[k]["sig"].shape[1] // 25); s = np.arange(0, n - 99, 100)
            if n >= 100: a_, _, c_ = np.meshgrid(s, np.arange(20), np.arange(10), indexing="ij"); k_.append(np.full(a_.size, k)); t_.append((a_ + 10 * c_).ravel())
    I["pm"] = (np.concatenate(k_), np.concatenate(t_)); Q = {d: S3(d, z[d]) for d in z}; PD = {d: pd_units(d, *I[d]) for d in z}
    for d in z: assert len(PD[d]) == len(z[d]["union"]), d
    vt = np.load(run(T0, "cnn", f) / "val_tuar.npz"); ve = np.load(run(JOINT, "cnn", f) / "val_tuev.npz"); QV = {"tuar": S3("tuar", vt), "tuev": S3("tuev", ve)}; PV = {"tuar": pd_units("tuar", *J["tuar"]), "tuev": pd_units("tuev", *J["tuev"])}
    assert len(PV["tuar"]) == len(vt["union"]) and len(PV["tuev"]) == len(ve["union"]); a, c, p = Q["tuev"]; ge = pd.DataFrame(dict(r=I["tuev"][0][p], t=PS.link_onsets(I["tuev"][0][p], I["tuev"][1][p]))); g = ge.groupby(["r", "t"]).ngroup().values; pat = z["tuev"]["patient"].astype(str)[p]; gp = pd.Series(pat).groupby(g).first().values; ng = np.bincount(g)
    if f == 1:
        x = PD["tuev"]; print(f"discharge networks alone, TUEV test: AUROC discharge against clean {auc(x, p, c):.3f}, against artifact {auc(x, p, a):.3f}; TUAR artifact units with p_D > 0.5: {100*(PD['tuar'][Q['tuar'][0]]>.5).mean():.1f} %, clean {100*(PD['tuar'][Q['tuar'][1]]>.5).mean():.1f} %", flush=True)
    for ar in ARCH:
        PT = {d: np.load(run(T0, ar, f) / f"test_{d}.npz")["P"] for d in z}; PJ = {d: np.load(run(JOINT, ar, f) / f"test_{d}.npz")["P"] for d in z}; vT = np.load(run(T0, ar, f) / "val_tuar.npz")["P"]; vJ = np.load(run(JOINT, ar, f) / "val_tuar.npz")["P"]; vE = np.load(H / "pair_cache" / f"val_tuev_{ar}_fold{f}.npy")
        assert len(vE) == len(PV["tuev"]); two = lambda P, q, w: P[:, 5].astype(np.float32) * (1 - q) ** w; Jw = {}
        for w in WS:
            s = {"tuar": two(vT, PV["tuar"], w), "tuev": two(vE, PV["tuev"], w)}; Jw[w] = .5 * np.mean([auc(s[d], *QV[d][:2]) for d in s]) + .5 * np.mean([auc(s[d], QV[d][0], QV[d][2]) for d in s if QV[d][2].any()])
        w2 = max(Jw, key=Jw.get) if FW is None else FW; wj = float(W[(ar, f)]); ve_T, ve_J = (np.load(run(x, ar, f) / "test_vepi.npz")["P"] for x in (T0, JOINT))
        M = {"TUAR-only": ({d: js(PT[d], 0) for d in z}, js(vT, 0), js(ve_T, 0), 0), "joint": ({d: js(PJ[d], wj) for d in z}, js(vJ, wj), js(ve_J, wj), wj), "detector pair": ({d: two(PT[d], PD[d], w2) for d in z}, two(vT, PV["tuar"], w2), two(ve_T, DV, w2), w2)}; vol = None
        for m, (s, sv, sx, w) in M.items():
            tv = float(np.quantile(sv[QV["tuar"][0]].astype(np.float64), .2)); te = np.quantile(s["tuev"][a], .2); r = np.bincount(g, s["tuev"][p] >= te); l, an = r == ng, r > 0; rj, _, L, A = V["outcomes"](sx, tv)
            if m == "TUAR-only": vol = rj[NO].mean()
            Lv = V["outcomes"](sx, float(np.quantile(sx[NO], 1 - vol)))[2]; ta, tc, tp = Q["tuar"]; tt = np.quantile(s["tuar"][ta], .2); x, y, _ = Q["pm"]
            rows.append(dict(arch=ar, model=m, fold=f, w=w, tuev_unit=100 * (s["tuev"][p] >= te).mean(), tuev_complete=100 * l.mean(), tuev_any=100 * an.mean(), tuev_auc=auc(s["tuev"], a, c), tuar_auc=auc(s["tuar"], ta, tc), tuar_clean=100 * (s["tuar"][tc] >= tt).mean(), tuar_seiz_unit=100 * (s["tuar"][tp] >= tt).mean(), pm_auc=auc(s["pm"], x, y), pm_sens=100 * (s["pm"][x] >= tv).mean(), pm_clean=100 * (s["pm"][y] >= tv).mean(), vepi_noied=100 * rj[NO].mean(), vepi_complete=100 * L.mean(), vepi_any=100 * A.mean(), vepi_equal=100 * Lv.mean()))
            out[(ar, m)] = dict(tuev_complete=(gp, l), tuev_any=(gp, an), vepi_complete=(EV.rec.values.astype(str), L), vepi_any=(EV.rec.values.astype(str), A), vepi_equal=(EV.rec.values.astype(str), Lv))
            h = 512; bn = np.searchsorted(np.quantile(s["pm"][::37], np.linspace(0, 1, h + 1)[1:-1]), s["pm"], side="right"); su, si = np.unique(z["pm"]["patient"].astype(str), return_inverse=True)
            out[(ar, m)]["pm_auc"] = tuple(np.bincount(si[q] * h + bn[q], minlength=len(su) * h).reshape(len(su), h).astype(float) for q in (x, y))
    print("fold", f, "done", flush=True); return rows, out
with ThreadPoolExecutor(3) as ex: Z = list(ex.map(fold, FOLDS))
R = pd.DataFrame([r for x in Z for r in x[0]]); R.to_csv(H / f"results/detector_pair_per_fold{TAG}.csv", index=False); O = [x[1] for x in Z]
def dist(ar, m, k):
    if k == "pm_auc":
        n = 30; r = np.random.default_rng(42); C = np.stack([np.bincount(r.integers(0, n, n), minlength=n) for _ in range(2000)]).astype(float); o = []
        for x in O: ha, hc = (C @ y for y in x[(ar, m)][k]); cs = np.cumsum(hc, -1); o.append(((cs - hc / 2) * ha).sum(-1) / (ha.sum(-1) * hc.sum(-1)))
        return np.array(o)
    P = np.array(sorted(set(O[0][(ar, m)][k][0]))); n = len(P); r = np.random.default_rng(42); C = np.stack([np.bincount(r.integers(0, n, n), minlength=n) for _ in range(NBT)]).astype(float); o = []
    for x in O: q, l = x[(ar, m)][k]; i = np.searchsorted(P, q); o.append(100 * (C @ np.bincount(i, l.astype(float), n)) / (C @ np.bincount(i, minlength=n)))
    return np.array(o)
def holm(p):
    o = np.argsort(p); q = np.empty(len(p)); m = 0.
    for i, j in enumerate(o): m = max(m, min(1., (len(p) - i) * p[j])); q[j] = m
    return q
G = R.groupby(["arch", "model"], sort=False).mean(numeric_only=True); FD = np.random.default_rng(43).integers(0, 5, (NBT, 5)); T = []
for k in ("tuev_complete", "tuev_any", "vepi_complete", "vepi_any", "vepi_equal", "pm_auc"):
    for x, y in (("detector pair", "TUAR-only"), ("detector pair", "joint")):
        L = []
        for ar in ARCH: d = dist(ar, x, k) - dist(ar, y, k); n = d.shape[1]; h = d[FD[:n].T, np.arange(n)].mean(0); d = d.mean(0); L.append(dict(metric=k, comparison=f"{x} - {y}", arch=ar, diff=G.loc[(ar, x), k] - G.loc[(ar, y), k], lo=np.quantile(d, .025), hi=np.quantile(d, .975), p=max(1 / n, 2 * min((d <= 0).mean(), (d >= 0).mean())), hier_lo=np.quantile(h, .025), hier_hi=np.quantile(h, .975)))
        for l, q in zip(L, holm(np.array([min(1, l["p"]) for l in L]))): l["p_holm"] = q
        T += L
A = []
for k in ("tuev_complete", "vepi_complete"):                                                                          # patients (TUEV: clusters) that lose every discharge, or at least half
    for ar in ARCH:
        for m in ("TUAR-only", "detector pair", "joint"):
            x = [pd.Series(o[(ar, m)][k][1].astype(float)).groupby(o[(ar, m)][k][0]).mean() for o in O]; A.append(dict(metric=k, arch=ar, model=m, n=len(x[0]), all_lost=100 * np.mean([(y == 1).mean() for y in x]), half_lost=100 * np.mean([(y >= .5).mean() for y in x]), any_lost=100 * np.mean([(y > 0).mean() for y in x])))
A = pd.DataFrame(A); A.to_csv(H / f"results/discharge_loss_per_patient{TAG}.csv", index=False); print(A.round(1).to_string())
T = pd.DataFrame(T); T.to_csv(H / f"results/detector_pair{TAG}.csv", index=False); pd.set_option("display.width", 260); pd.set_option("display.max_columns", 40); print(G.drop(columns="fold").round(3).to_string()); print(T.round(4).to_string()); print(R[R.model == "detector pair"].pivot(index="arch", columns="fold", values="w").to_string())
