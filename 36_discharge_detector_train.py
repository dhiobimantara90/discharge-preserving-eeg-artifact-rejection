"""36_discharge_detector_train.py -- Separate discharge detector trained on the TUEV training patients (three runs) and its score on vEpiSet
without artifact rejection (Supplementary Section S5).
OUT  runs_discharge/net<seed>.pt, results/discharge_detector_vepiset.csv.gz
RUN  python 36_discharge_detector_train.py   (after step 9)"""
import sys, time
from pathlib import Path
import numpy as np, pandas as pd, h5py, torch, torch.nn as nn
from sklearn.metrics import roc_auc_score
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H)); import common as K, partition as PS
N = H / "runs_discharge"; N.mkdir(exist_ok=True)
B = K.BIT; dev = torch.device("cuda"); t0 = time.time()

class Net(nn.Module):
    def __init__(s, d=64):
        super().__init__()
        b = lambda i, o, k, st: nn.Sequential(nn.Conv1d(i, o, k, st, k // 2), nn.BatchNorm1d(o), nn.GELU())
        s.e = nn.Sequential(b(1, 32, 25, 2), nn.MaxPool1d(2), b(32, 64, 11, 2), nn.MaxPool1d(2), b(64, d, 7, 1), b(d, d, 7, 1))
        s.h = nn.Sequential(nn.Linear(4 * d, 64), nn.GELU(), nn.Dropout(0.5), nn.Linear(64, 1))
    def forward(s, x):                                                   # x (B, 20, 750)
        z = s.e(x.reshape(-1, 1, 750)); z = torch.cat([z.mean(-1), z.amax(-1)], 1).view(len(x), 20, -1)
        return s.h(torch.cat([z.mean(1), z.amax(1)], 1)).squeeze(1)

def blank(x, share, g):
    """zero a share of the channel-seconds; share (B,)"""
    m = torch.rand(len(x), 20, 3, device=x.device, generator=g) >= share[:, None, None]
    return x * m.repeat_interleave(250, 2)

def tuev(split):
    S = PS.splits(1); X, Y, G, P = [], [], [], []
    with h5py.File(H / "cache" / "tuev.h5", "r") as f:
        for k in f:
            if S[k][2] != split or S[k][0] != "tuev": continue
            lab = f[k]["lab"][:]; n = min(lab.shape[1], f[k]["sig"].shape[1] // 25); a = (lab[:, :n] != 0).any(0)
            st = [b for s0 in np.flatnonzero(a & ~np.r_[False, a[:-1]]) for b in range(s0, n, 10) if a[s0:b + 5].all()]
            for b in st:
                if b < 10 or b + 20 > n: continue
                c = lab[:, b:b + 10]; w = np.bitwise_or.reduce(lab[:, b - 10:b + 20].ravel()); cov = lambda q: ((c >> B[q]) & 1).mean(1).max()
                pos = max(cov(q) for q in ("SPSW", "GPED", "PLED")) >= 0.5
                if pos: g = next(q for q in ("SPSW", "GPED", "PLED") if cov(q) >= 0.5)
                elif w & K.ANY_PATH: continue
                else: g = "EYEM" if cov("EYEM") >= .5 else "ARTF" if cov("ARTF") >= .5 else "BCKG"
                X.append(np.arcsinh(f[k]["sig"][:, (b - 10) * 25:(b + 20) * 25].astype(np.float32) / 10)); Y.append(pos); G.append(g); P.append(S[k][1])
    return torch.from_numpy(np.stack(X)), np.array(Y), np.array(G), np.array(P)

@torch.no_grad()
def logits(m, X, share=0.0):
    m.eval(); g = torch.Generator(dev).manual_seed(0)
    return torch.cat([m(blank(x.to(dev), torch.full((len(x),), share, device=dev), g)).float() for x in X.split(1024)]).cpu().numpy()

if __name__ == "__main__":
    Xt, yt, gt, pt = tuev("train"); Xv, yv, gv, pv = tuev("val"); print("train", pd.Series(gt).value_counts().to_dict(), "val", pd.Series(gv).value_counts().to_dict(), f"{time.time()-t0:.0f} s", flush=True)
    w = np.zeros(len(yt))
    for g in np.unique(gt):
        for p in np.unique(pt[gt == g]): m = (gt == g) & (pt == p); w[m] = 1 / m.sum() / len(np.unique(pt[gt == g]))
    w = torch.from_numpy(w); XT, yT = Xt.to(dev), torch.from_numpy(yt.astype(np.float32)).to(dev)
    for seed in range(3):
        torch.manual_seed(seed); m = Net().to(dev); opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=1e-2); g = torch.Generator(dev).manual_seed(seed); best, bad = 0, 0
        for ep in range(30):
            m.train()
            for _ in range(150):
                i = torch.multinomial(w, 128, True).to(dev); x = XT[i] * (0.8 + 0.45 * torch.rand(128, 1, 1, device=dev, generator=g))
                x = blank(x, 0.6 * torch.rand(128, device=dev, generator=g), g); loss = nn.functional.binary_cross_entropy_with_logits(m(x), yT[i])
                opt.zero_grad(); loss.backward(); opt.step()
            v0, v3 = roc_auc_score(yv, logits(m, Xv)), roc_auc_score(yv, logits(m, Xv, .3)); v = (v0 + v3) / 2
            if v > best: best, bad = v, 0; torch.save(m.state_dict(), N / f"net{seed}.pt"); b = (ep, v0, v3)
            else: bad += 1
            if bad >= 6: break
        print(f"seed {seed}: best epoch {b[0]}, val AUROC {b[1]:.3f}, with 30 % blanked {b[2]:.3f} | {time.time()-t0:.0f} s", flush=True)
    nets = []
    for seed in range(3): m = Net().to(dev); m.load_state_dict(torch.load(N / f"net{seed}.pt", weights_only=True)); nets.append(m)
    E = pd.read_csv(H / "results" / "vepiset_events.csv"); R = []
    with h5py.File(H / "cache" / "vepi.h5", "r") as f:
        for k in f:
            x = torch.from_numpy(np.arcsinh(f[k]["sig"][:].astype(np.float32) / 10)); n = x.shape[1] // 2500 * 10; x = x[:, : n * 250]
            u = x.unfold(1, 750, 250).permute(1, 0, 2); s = np.full((3, n), np.nan); s[:, 1:n - 1] = [logits(q, u) for q in nets]
            ev = np.zeros(n, bool); e = E.sec[E.rec == k].values; ev[e] = True; far = np.ones(n, bool)
            for j in e: far[max(0, j - 3): j + 4] = False
            R.append(pd.DataFrame(dict(rec=k, sec=np.arange(n), ied=bool(f[k].attrs["has_ied"]), ev=ev, far=far, s0=s[0], s1=s[1], s2=s[2])))
    R = pd.concat(R).dropna(); R["s"] = R[["s0", "s1", "s2"]].mean(axis=1); R.to_csv(H / "results" / "discharge_detector_vepiset.csv.gz", index=False); L = []
    for c in ("s0", "s1", "s2", "s"):
        p, n1, n2 = R[c][R.ev], R[c][~R.ied], R[c][R.ied & R.far]; q = np.quantile(n1, .95)
        a = lambda n: roc_auc_score(np.r_[np.ones(len(p)), np.zeros(len(n))], np.r_[p, n]); L.append(dict(score=c, auroc_vs_normal=a(n1), auroc_within=a(n2), sens_at_spec95=(p >= q).mean()))
    print(f"events {R.ev.sum()}, normal seconds {(~R.ied).sum()}\n" + pd.DataFrame(L).round(3).to_string(index=False), f"\n{time.time()-t0:.0f} s")
