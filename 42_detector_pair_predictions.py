"""
42_detector_pair_predictions.py -- Predictions for the detector pair (Supplementary Section S7). No network is trained.
RULE (fixed before any result): s(u) = p_ANY(u; TUAR-only network) * (1 - p_D(second of u))^w, with p_D the mean
sigmoid-logit output of the three discharge networks of script 36 (trained on the TUEV training patients), w from
{0, 0.25, 0.5, 1, 2} by the criterion J of the manuscript on the TUAR and TUEV validation patients, and the thresholds of the other detectors.
OUT  pair_cache/D_<ds>.npz (one value per second; tuev: per unit start), pair_cache/val_tuev_<arch>_fold<f>.npy (TUAR-only networks)
RUN  python 42_detector_pair_predictions.py D; python 42_detector_pair_predictions.py val   (after steps 4, 9, and 16)
"""
import sys, re, time
from pathlib import Path
import numpy as np, pandas as pd, h5py, torch
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H)); import common as K, partition as PS
C = H / "pair_cache"; C.mkdir(exist_ok=True); t0 = time.time(); part = sys.argv[1]
from importlib import import_module
M36 = import_module("36_discharge_detector_train"); Net, dev = M36.Net, M36.dev
SPL = PS.splits(1, exclude=True)

if part == "D":
    nets = []
    for s in range(3): m = Net().to(dev); m.load_state_dict(torch.load(H / f"runs_discharge/net{s}.pt", weights_only=True)); nets.append(m.eval())
    @torch.no_grad()
    def logit(sig, st):                                                      # sig (20, n) uV; st = first sample of the 3-s windows
        x = torch.from_numpy(np.arcsinh(sig.astype(np.float32) / 10)).to(dev); st = torch.as_tensor(np.clip(st, 0, sig.shape[1] - 750), device=dev); o = []
        for q in st.split(512):
            w = x[:, q[:, None] + torch.arange(750, device=dev)].permute(1, 0, 2)
            with torch.autocast("cuda", dtype=torch.bfloat16): o.append(sum(n(w).float() for n in nets) / 3)
        return torch.cat(o).cpu().numpy()
    for ds in ("vepi", "tuev", "tuar", "pm"):
        out = {}
        with h5py.File(H / "cache" / f"{ds}.h5", "r") as f:
            for k in f:
                n = f[k]["sig"].shape[1]
                if n < 750: continue
                if ds == "tuev":
                    if SPL[k][2] not in ("val", "test"): continue
                    lab = f[k]["lab"][:, : n // 25]; a = lab != 0; b = set()
                    for d in range(20):
                        e = np.flatnonzero(np.diff(np.r_[False, a[d], False].astype(int)));
                        for s0, s1 in zip(e[::2], e[1::2]): b.update(range(s0, s1 - 9, 10))
                    b = np.array(sorted(b))
                    if len(b): out[k] = np.stack([b, logit(f[k]["sig"][:], b * 25 - 250)])
                else: out[k] = logit(f[k]["sig"][:], np.arange(n // 250) * 250 - 250)
        np.savez(C / f"D_{ds}.npz", **out); print(ds, len(out), f"{time.time()-t0:.0f} s", flush=True)
else:
    src = (H / "21_vepiset_external.py").read_text(encoding="utf-8"); src = src[: src.index("# ------------------------------------------------------------------ check")]; sys.argv = ["21"]; V = dict(__name__="v", __file__=str(H / "x.py")); exec(src, V)
    @torch.no_grad()
    def val_units(m, f):
        o = []
        for k in f:
            if SPL[k][0] != "tuev" or SPL[k][2] != "val": continue
            lab, sig = f[k]["lab"][:], f[k]["sig"][:]; n10 = min(lab.shape[1], sig.shape[1] // 25)
            if n10 < 100: continue
            ann = lab[:, :n10] != 0; st = ann & ~np.concatenate([np.zeros((20, 1), bool), ann[:, :-1]], 1); en = ann & ~np.concatenate([ann[:, 1:], np.zeros((20, 1), bool)], 1); us = np.zeros((20, n10 + 100), bool)
            for d in range(20):
                for s0, e0 in zip(np.flatnonzero(st[d]), np.flatnonzero(en[d])): us[d, np.arange(s0, e0 - 8, 10)] = True
            for off in np.unique(np.flatnonzero(st.any(0)) % 10):
                starts = np.arange(off, n10 - 99, 100)
                if not len(starts): continue
                u = starts[:, None] + 10 * np.arange(10); keep = np.stack([us[d][u] for d in range(20)], 1); hit = keep.any((1, 2)); P = np.zeros((len(starts), 20, 10, 7), np.float32)
                for q in np.array_split(np.flatnonzero(hit), max(1, -(-hit.sum() // 64))):
                    if len(q): P[q] = V["predict_x"](m, np.stack([sig[:, s * 25: s * 25 + 2500] for s in starts[q]]))
                o.append(P[keep].astype(np.float16))
        return np.concatenate(o)
    def predict_x(m, x):
        with torch.autocast("cuda", dtype=torch.bfloat16): z = m(torch.from_numpy(V["xin"](x)).to(dev))
        return torch.sigmoid(z.float()).cpu().numpy()
    V["predict_x"] = predict_x
    with h5py.File(H / "cache/tuev.h5", "r") as f:
        ref = np.load(H / "runs/tuar+tuev_path-neg_cnn_fold1_run1/val_tuev.npz")["P"]; q = val_units(V["load_model"]("tuar+tuev_path-neg", "cnn", 1), f); print("check with the saved joint CNN: units", len(q), len(ref), "max |difference|", np.abs(q.astype(np.float32) - ref).max(), flush=True)
        for a in ("cnn", "main", "eegnet", "shallow", "conformer"):
            for fo in range(1, 6): np.save(C / f"val_tuev_{a}_fold{fo}.npy", val_units(V["load_model"]("tuar_path-none", a, fo), f)); print(a, fo, f"{time.time()-t0:.0f} s", flush=True)
