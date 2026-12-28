"""
45_event_linking.py -- Sensitivity of the TUEV event results to the linking limit of partition.link_onsets (Supplementary Section S1).
Complete rejection per architecture for limits of 0 (identical onsets) to 0.4 s: rates, joint - TUAR-only difference with the
patient bootstrap (10000 draws, seed 42) and Holm-adjusted p over the five architectures. No training; reads the saved outputs.
The second part describes the annotations and signals behind the rule and reads no detector output: gaps between successive onsets in
the .rec files of the test set, and time shift of the sharpest deflection between neighboring onsets.
OUT results/event_linking_limits.csv, results/event_linking_annotations.csv
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H))
src = (H / "14_event_bootstrap.py").read_text(encoding="utf-8").split("# per[(ds, model, metric)][fold]")[0]
exec(compile(src, "14_event_bootstrap.py", "exec"))

D, pats = {}, None
for fold in range(1, 6):
    rec, b = unit_index("tuev", fold)
    for key, (run, w) in models(fold).items():
        if key[0] == "energy": continue
        z = np.load(H / "runs" / f"{run}_fold{fold}_run1" / "test_tuev.npz"); Q = z["P"].astype(np.float32); s = Q[:, 5] * (1 - Q[:, 6]) ** w
        art, path = sets("tuev", z["cov"].astype(np.float32), z["union"]); rej = s >= np.quantile(s[art], 0.2)
        for gap in range(5):
            df = pd.DataFrame(dict(rec=rec[path], t=PS.link_onsets(rec[path], b[path], gap), rej=rej[path], pat=z["patient"][path]))
            g = df.groupby(["rec", "t"]).agg(pat=("pat", "first"), lost=("rej", "all"))
            D[(gap, key, fold)] = (g.pat.values, g.lost.values.astype(float))
pats = np.unique(np.concatenate([p for p, _ in D.values()])); rng = np.random.default_rng(42)
C = np.stack([np.bincount(rng.integers(0, len(pats), len(pats)), minlength=len(pats)) for _ in range(NBOOT)])


def holm(p):
    o = np.argsort(p); out = np.empty(len(p)); run = 0.0
    for i, j in enumerate(o): run = max(run, min(1.0, (len(p) - i) * p[j])); out[j] = run
    return out


def boot(gap, key):
    pt, bs = [], []
    for f in range(1, 6):
        p, v = D[(gap, key, f)]; i = np.searchsorted(pats, p); n = len(pats)
        pt.append(v.mean()); bs.append(C @ np.bincount(i, v, n) / np.maximum(C @ np.bincount(i, minlength=n), 1))
    return 100 * np.mean(pt), 100 * np.mean(bs, 0)


rows = []
for gap in range(5):
    R = []
    for a in ARCHS:
        j, bj = boot(gap, (a, "joint")); t, bt = boot(gap, (a, "TUAR-only")); d = bj - bt
        R.append(dict(limit_s=gap / 10, events=len(D[(gap, (a, "joint"), 1)][0]), arch=a, tuar_only=t, joint=j, diff=j - t, lo=np.quantile(d, .025),
                      hi=np.quantile(d, .975), p=min(1.0, max(1 / NBOOT, 2 * min((d <= 0).mean(), (d >= 0).mean())))))
    R = pd.DataFrame(R); R["p_holm"] = holm(R.p.values); rows.append(R)
R = pd.concat(rows); R.to_csv(H / "results" / "event_linking_limits.csv", index=False); print(R.round(4).to_string(index=False))

# ---------------- annotations and signals behind the rule (no detector output)
S = PS.splits(1); T = H.parent / "TUEV"; keep = {k for k, v in S.items() if v[0] == "tuev" and v[2] == "test"}
R = {f"eval_{p.stem}": p for p in T.rglob("*.rec") if "eval" in str(p.relative_to(T)).lower()}; TCP = [i for i in range(22) if i not in (8, 13)]          # two ear derivations left out
D = []
for k in sorted(keep):
    kk = k if k in R else next((x for x in R if x.rstrip("_") == k.rstrip("_")), None); assert kk, k
    for l in R[kk].read_text().split():
        c, a, b, q = l.split(","); q = int(float(q))
        if q in (1, 2, 3): D.append((k, int(c), int(round(float(a) * 10)), q))
D = pd.DataFrame(D, columns=["r", "ch", "t", "q"]).drop_duplicates().sort_values(["r", "t", "ch"])
same = D.sort_values(["r", "ch", "t"]).groupby(["r", "ch"]).t.diff().dropna(); U = D[["r", "t"]].drop_duplicates().sort_values(["r", "t"]); al = U.groupby("r").t.diff().dropna()
PAIRS = {}; 
with h5py.File(H / "cache/tuev.h5", "r") as f:
    names = [str(x) for x in f.attrs["derivations"]]
    for r, d in D.groupby("r"):
        sig = f[r]["sig"][:].astype(np.float32); G = {t: v.ch.values for t, v in d.groupby("t")}; ts = sorted(G)
        def peak(t):
            o = []
            for c in G[t]:
                if c not in TCP: continue
                y = sig[TCP.index(c), t * 25: t * 25 + 250]
                if len(y) == 250: s = np.abs(np.diff(np.convolve(y, np.ones(5) / 5, "same"))); o.append(t / 10 + s[5:-5].argmax() / 250)
            return np.median(o) if o else np.nan
        pk = {t: peak(t) for t in ts}
        for a, b in zip(ts, ts[1:]):
            if b - a <= 12: PAIRS.setdefault(b - a, []).append(pk[b] - pk[a])
A = pd.DataFrame([dict(gap_s=g / 10, onsets_same_derivation=int((same == g).sum()), onsets_all_derivations=int((al == g).sum()), pairs=int(np.isfinite(PAIRS.get(g, [])).sum()),
                       same_deflection_percent=100 * np.mean(np.abs(np.array(PAIRS[g])[np.isfinite(PAIRS[g])]) <= .15) if g in PAIRS else np.nan) for g in range(1, 13)])
A.to_csv(H / "results" / "event_linking_annotations.csv", index=False); print(A.round(1).to_string(index=False))
