"""
38_shared_recordings.py -- recordings shared by TUAR and TUEV and repeated within TUEV, found by the signals.
Patient identifiers of the two releases do not correspond, so every TUEV file is searched in all TUAR and TUEV recordings.
SEARCH   signals of the cache averaged to 62.5 Hz; three 8-s snippets per TUEV file (at 15, 50, and 85 % of the recording)
         on three derivations; highest normalized cross-correlation over all positions, mean over the derivations.
CONFIRM  candidates above 0.9: correlation over all 20 derivations and the whole overlap at the lag found; a shared
         recording has r > 0.98 over at least 60 s.
OUT      results/shared_recordings.csv
RUN      after step 2 (cache); python 38_shared_recordings.py <part 0-3>  (four parts, in parallel), then  python 38_shared_recordings.py merge
"""
import sys, time
from pathlib import Path
import numpy as np, pandas as pd, h5py
H = Path(__file__).resolve().parent; OUT = H / "results"; L = 500; DER = [2, 7, 12]
if sys.argv[1] != "merge":
    import torch
    part = int(sys.argv[1]); dev = "cuda"; torch.cuda.set_per_process_memory_fraction(.4); t0 = time.time()
    E, A = h5py.File(H / "cache" / "tuev.h5", "r"), h5py.File(H / "cache" / "tuar.h5", "r")
    dec = lambda x: x[:, : x.shape[1] // 4 * 4].astype(np.float32).reshape(len(x), -1, 4).mean(-1)
    Q, N = [], []
    for k in list(E)[part::4]:
        s = dec(E[k]["sig"][:]); n = s.shape[1]
        for a in sorted({int(f * max(n - L, 0)) for f in (.15, .5, .85)}):
            q = s[DER][:, a: a + L]
            if q.shape[1] < L or q.std(-1).min() < 1: continue
            q = q - q.mean(-1, keepdims=True); Q.append(q / np.sqrt((q ** 2).sum(-1, keepdims=True))); N.append((k, a))
    Q = torch.from_numpy(np.stack(Q)).to(dev); C = set()
    for corp, F in (("tuar", A), ("tuev", E)):
        for k in F:
            s = torch.from_numpy(dec(F[k]["sig"][:])[DER]).to(dev); n = s.shape[1]
            if n < L: continue
            m = 1 << int(np.ceil(np.log2(n + L))); f = torch.fft.rfft(s, m); d = s.double(); pad = torch.nn.functional.pad
            c1, c2 = pad(d.cumsum(-1), (1, 0)), pad((d ** 2).cumsum(-1), (1, 0)); mu = c1[:, L:] - c1[:, :-L]
            sd = (c2[:, L:] - c2[:, :-L] - mu ** 2 / L).clamp(min=1).sqrt().float()
            for i in range(0, len(Q), 32):
                v, p = (torch.fft.irfft(f[None] * torch.fft.rfft(Q[i: i + 32], m).conj(), m)[..., : n - L + 1] / sd).mean(1).max(-1)
                for j in torch.nonzero(v > .9)[:, 0].tolist():
                    q, a = N[i + j]
                    if q != k: C.add((q, corp, k, p[j].item() - a))
    R = []
    for q, corp, k, lag in sorted(C):
        x, y = dec(E[q]["sig"][:]), dec((A if corp == "tuar" else E)[k]["sig"][:])
        x, y = (x, y[:, lag:]) if lag >= 0 else (x[:, -lag:], y); n = min(x.shape[1], y.shape[1])
        R.append(dict(tuev_file=q, corpus=corp, recording=k, lag_s=lag / 62.5, overlap_s=n / 62.5, r=np.corrcoef(x[:, :n].ravel(), y[:, :n].ravel())[0, 1]))
    pd.DataFrame(R).to_csv(OUT / f"_shared_{part}.csv", index=False); print(part, len(N), "snippets", len(R), "candidates", f"{time.time() - t0:.0f} s")
else:
    R = pd.concat([pd.read_csv(OUT / f"_shared_{i}.csv") for i in range(4)]).sort_values(["corpus", "tuev_file", "recording"])
    ok = (R.r > .98) & (R.overlap_s >= 60); print("rejected candidates\n" + R[~ok].to_string(index=False)); R = R[ok]
    R = R[(R.corpus == "tuar") | (R.tuev_file < R.recording)]; R.round(4).to_csv(OUT / "shared_recordings.csv", index=False)
    [(OUT / f"_shared_{i}.csv").unlink() for i in range(4)]; R["part"] = R.tuev_file.str[:5]
    print(R.round(4).to_string(index=False)); print(R.groupby(["corpus", "part"]).agg(pairs=("r", "size"), files=("tuev_file", "nunique"), recordings=("recording", "nunique"), r_min=("r", "min")))
