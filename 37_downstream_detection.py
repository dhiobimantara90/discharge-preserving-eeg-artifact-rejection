"""37_downstream_detection.py -- Discharge detection on vEpiSet (Supplementary Table S12) after the channel-seconds rejected by the artifact detectors are blanked.
Per 3-s window and derivation the encoder is run once for each of the 8 blanking patterns, so all conditions share it.
RUN  python 37_downstream_detection.py   (after step 9 and 36_discharge_detector_train.py)"""
import sys, time
from pathlib import Path
import numpy as np, pandas as pd, h5py, torch
from sklearn.metrics import roc_auc_score
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H)); import common as K
from importlib import import_module
M36 = import_module("36_discharge_detector_train"); Net, dev = M36.Net, M36.dev
t0 = time.time(); B = K.BIT; FAM = ["EYEM", "CHEW", "MUSC", "ELEC", "SHIV"]; ARCHS = ["cnn", "main", "eegnet", "shallow", "conformer"]; NB = 2000
W = pd.read_csv(H / "results" / "architectures_per_fold.csv").query("cfg == 'tuar+tuev_path-neg' and score == 'pathology-aware' and dataset == 'tuar'").set_index(["arch", "fold"]).w
U = dict(np.load(H / "cache" / "vepi_units.npz")); f5 = h5py.File(H / "cache" / "vepi.h5", "r"); RECS = sorted(f5); IED = np.array([bool(f5[k].attrs["has_ied"]) for k in RECS])
E = pd.read_csv(H / "results" / "vepiset_events.csv"); normal = ~IED[U["rec"]]; rng = np.random.default_rng(42)
sc = lambda q, w: q["P"][:, 5].astype(np.float32) * (1 - q["P"][:, 6].astype(np.float32)) ** w
REJ = {("-", "no rejection", 0): np.zeros(len(U["rec"]), bool)}
def shuffled(r):                                                          # same number of rejected units in every recording
    o = r.copy()
    for i in range(len(RECS)): m = np.flatnonzero(U["rec"] == i); o[m] = rng.permutation(r[m])
    return o
for a in ARCHS:
    for f in range(1, 6):
        S, T = {}, {}
        for mdl, cfg, w in (("TUAR-only", "tuar_path-none", 0.0), ("joint", "tuar+tuev_path-neg", float(W[(a, f)]))):
            d = H / "runs" / f"{cfg}{'' if a == 'main' else '_' + a}_fold{f}_run1"; v = np.load(d / "val_tuar.npz"); art = np.any(np.stack([v["cov"][:, B[c]] >= .5 for c in FAM], 1), 1)
            S[mdl], T[mdl] = sc(np.load(d / "test_vepi.npz"), w), np.quantile(sc(v, w)[art].astype(np.float64), .2); REJ[(a, mdl, f)] = S[mdl] >= T[mdl]
        q = REJ[(a, "TUAR-only", f)][normal].mean(); REJ[(a, "joint, equal volume", f)] = S["joint"] >= np.quantile(S["joint"][normal], 1 - q)
        REJ[(a, "random, volume of TUAR-only", f)] = shuffled(REJ[(a, "TUAR-only", f)]); REJ[(a, "random, volume of joint", f)] = shuffled(REJ[(a, "joint", f)])
KEY = list(REJ); print(len(KEY), "conditions |", f"{time.time()-t0:.0f} s", flush=True)
nets = []
for s in range(3): m = Net().to(dev); m.load_state_dict(torch.load(H / "runs_discharge" / f"net{s}.pt", weights_only=True)); nets.append(m.eval())
PAT = torch.tensor([[(p >> j) & 1 for j in range(3)] for p in range(8)], device=dev, dtype=torch.float32)      # 1 = blanked
OUTS, EV, REC = [], [], []
with torch.no_grad():
    for i, k in enumerate(RECS):
        u = U["rec"] == i; n = int(U["sec"][u].max()) + 1; M = np.zeros((len(KEY), n, 20), bool)
        for c, q in enumerate(KEY): M[c, U["sec"][u], U["der"][u]] = REJ[q][u]
        x = torch.from_numpy(np.arcsinh(f5[k]["sig"][:, : n * 250].astype(np.float32) / 10)).to(dev).unfold(1, 750, 250).permute(1, 0, 2)       # (n-2, 20, 750)
        M = torch.from_numpy(M).to(dev).long(); code = M[:, :-2] + 2 * M[:, 1:-1] + 4 * M[:, 2:]; lg = 0
        for net in nets:
            Z = []
            for p in range(8):
                with torch.autocast("cuda", dtype=torch.bfloat16): y = (x * (1 - PAT[p]).repeat_interleave(250)).reshape(-1, 1, 750); z = torch.cat([net.e(q) for q in y.split(8192)]); Z.append(torch.cat([z.mean(-1), z.amax(-1)], 1).view(len(x), 20, -1).float())
            Z = torch.stack(Z, 2)                                         # (n-2, 20, 8, 2d)
            r = []
            for c in range(len(KEY)):
                z = torch.gather(Z, 2, code[c][:, :, None, None].expand(-1, -1, 1, Z.shape[-1])).squeeze(2); r.append(net.h(torch.cat([z.mean(1), z.amax(1)], 1)).squeeze(1).float())
            lg = lg + torch.stack(r) / 3
        e = np.zeros(n, bool); e[E.sec[E.rec == k].values] = True; OUTS.append(lg.cpu().numpy()); EV.append(e[1:-1]); REC.append(np.full(n - 2, i))
        if i % 20 == 0: print(k, f"{time.time()-t0:.0f} s", flush=True)
L, ev, rc = np.concatenate(OUTS, 1), np.concatenate(EV), np.concatenate(REC); neg = ~IED[rc]
base = pd.read_csv(H / "results" / "discharge_detector_vepiset.csv.gz").sort_values(["rec", "sec"]); print("check against step 1: max |difference| =", np.abs(np.sort(base.s.values) - np.sort(L[0])).max())
pos_i, neg_i = np.flatnonzero(IED), np.flatnonzero(~IED); q0 = np.quantile(L[0][neg], .95); R = []; BS = {}
CP = np.stack([np.bincount(rng.integers(0, len(pos_i), len(pos_i)), minlength=len(pos_i)) for _ in range(NB)]); nE = np.array([ev[rc == i].sum() for i in pos_i])
for c, q in enumerate(KEY):
    s = L[c]; th = np.quantile(s[neg], .95); h = s >= th; hit = np.array([h[(rc == i) & ev].sum() for i in pos_i]); h0 = s >= q0
    R.append(dict(arch=q[0], condition=q[1], fold=q[2], auroc=100 * roc_auc_score(np.r_[np.ones(ev.sum()), np.zeros(neg.sum())], np.r_[s[ev], s[neg]]), sens95=100 * h[ev].mean(),
                  sens_fixed_threshold=100 * h0[ev].mean(), alarm_fixed_threshold=100 * h0[neg].mean(), rejected_normal=100 * REJ[q][normal].mean())); BS[q] = 100 * (CP @ hit) / (CP @ nE)
R = pd.DataFrame(R); R.to_csv(H / "results" / "downstream_detection_per_fold.csv", index=False); G = R.groupby(["arch", "condition"], sort=False).mean(numeric_only=True).drop(columns="fold"); D = []
b = lambda a, kd: np.mean([BS[(a, kd, f)] for f in range(1, 6)], 0)
for a in ARCHS:
    for x, y in (("joint", "TUAR-only"), ("joint, equal volume", "TUAR-only"), ("joint", "random, volume of joint"), ("joint", None), ("TUAR-only", None)):
        d = b(a, x) - (b(a, y) if y else BS[KEY[0]]); D.append(dict(arch=a, difference=f"{x} - {y or 'no rejection'}", sens95=G.loc[(a, x), "sens95"] - (G.loc[(a, y), "sens95"] if y else R.sens95[0]), lo=np.quantile(d, .025), hi=np.quantile(d, .975)))
pd.set_option("display.width", 220); txt = G.round(1).to_string() + "\n\nDifference in sensitivity at 95 % specificity (patient bootstrap, fixed thresholds)\n" + pd.DataFrame(D).round(1).to_string(index=False)
(H / "results" / "downstream_detection.txt").write_text(txt, encoding="utf-8"); print(txt, f"\n{time.time()-t0:.0f} s")
