"""
39_apply_exclusions.py -- removes shared and repeated recordings from the stored test predictions.
Rules in partition.exclusions(); the units left out have the split "excluded" in partition.splits(). The full predictions
are kept as test_<ds>_all.npz, and test_<ds>.npz holds the remaining units. In TUEV, "patient" becomes the file cluster.
No network is run. Repeated calls start again from the full predictions.
RUN  python 39_apply_exclusions.py runs runs_lgbm      after scripts 04 and 05, before script 06; again with "runs" after script 32.
     Script 27 reads the reduced test sets itself, so that runs_peh needs no filter.
"""
import re, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, h5py
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H)); import partition as PS, common as K

src = (H / "14_event_bootstrap.py").read_text(encoding="utf-8")
NS = {"__file__": str(H / "x.py"), "__name__": "x"}; exec(src[: src.index("def models(fold)")], NS)   # unit_index
KEEP = {}


def units_lgbm(ds, full):
    """recording of every unit in the order of 05_train_lightgbm.py (whole seconds, or annotated events of TUEV)."""
    recs = [k for k, v in full.items() if v[0] == ds and v[2] == "test"]; path = H / "cache" / f"{ds}.h5"
    if ds == "tuev": return np.concatenate([np.repeat(u["rec"], u["union"].size) for u in K.iter_units(path, recs=recs)])
    with h5py.File(path, "r") as f: return np.repeat(recs, [20 * min(f[k]["sig"].shape[1] // K.FS, f[k]["lab"].shape[1] // K.LR) for k in recs])


def index(ds, fold, lgbm=False):
    """recording of every unit of the full test file, and the mask of the units kept."""
    if ds == "tuev": fold = 1                                                   # same test files in every fold
    if (ds, fold, lgbm) not in KEEP:
        full, red = PS.splits(fold, exclude=False), PS.splits(fold); old = NS["PS"].splits
        NS["PS"].splits = lambda f: full
        rec = units_lgbm(ds, full) if lgbm else NS["unit_index"](ds, fold)[0]; NS["PS"].splits = old
        u, inv = np.unique(rec, return_inverse=True)
        KEEP[(ds, fold, lgbm)] = (np.array([red[k][2] == "test" for k in u])[inv], np.array([red[k][1] for k in u])[inv])
    return KEEP[(ds, fold, lgbm)]


def one(job):
    d, ds, fold = job; f, g = d / f"test_{ds}.npz", d / f"test_{ds}_all.npz"
    m, pat = index(ds, fold, "lgbm" in str(d.parent)); n = len(m)
    if f.exists():
        with np.load(f) as z: full = len(z["union"]) == n                       # new predictions of the training script
        if full or not g.exists(): f.replace(g)
    with np.load(g) as z: Z = {k: z[k] for k in z.files}
    assert len(Z["union"]) == n, (d.name, ds, len(Z["union"]), n)
    if ds == "tuar": assert (Z["patient"].astype(str) == pat.astype(str)).all(), d.name
    out = {k: (v[m] if v.ndim and len(v) == n else v) for k, v in Z.items()}; out["patient"] = pat[m]
    t = d / f"_tmp_{ds}.npz"; np.savez(t, **out); t.replace(f); return n, int(m.sum())


if __name__ == "__main__":
    jobs = []
    for r in map(Path, sys.argv[1:]):
        for d in sorted(r.iterdir()):
            if not re.search(r"fold\d", d.name) or "SMOKE" in d.name: continue
            fold = int(re.search(r"fold(\d)", d.name)[1])
            jobs += [(d, ds, fold) for ds in ("tuev", "tuar") if (d / f"test_{ds}.npz").exists() or (d / f"test_{ds}_all.npz").exists()]
    for ds, f, g in sorted({(j[1], j[2], "lgbm" in str(j[0].parent)) for j in jobs}):       # before the threads start
        m = index(ds, f, g)[0]; print(ds, "fold", f, "LightGBM" if g else "", "units", len(m), "kept", int(m.sum()), flush=True)
    with ThreadPoolExecutor(6) as ex: L = list(ex.map(one, jobs))
    print(len(L), "files filtered")
