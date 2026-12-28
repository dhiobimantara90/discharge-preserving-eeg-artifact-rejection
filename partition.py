"""
partition.py -- the patient/subject splits of 04_train_detector.py as a reusable function (identical logic; the
training script's split is checked against this one by 05_train_lightgbm.py through runs/*/split.json when present), and
the recordings that are left out of the test sets because they occur in the training data or twice in TUEV.
"""
import glob
from pathlib import Path
import numpy as np, pandas as pd, h5py

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
SEED = 42
BIT = dict(SHIV=4, SEIZ=9, CHEW=1)


def exclusions():
    """Recordings left out of the test sets (results/shared_recordings.csv, script 38), found by identical signals.
    TUEV evaluation files are linked into clusters by class and number or by an identical signal. Left out: the second file of
    every repeated pair, every cluster with a TUAR recording, and in TUAR the patients with a recording in TUEV training.
    -> (set of TUEV files, set of TUAR patients, function TUEV evaluation file -> cluster)"""
    R = pd.read_csv(HERE / "results" / "shared_recordings.csv"); ev = R.tuev_file.str.startswith("eval_"); par = {}
    code = lambda f: "/".join(f.split("_")[:3])                                 # eval_<class>_<number>_...
    def find(x):
        while par.get(x, x) != x: x = par[x]
        return x
    rep = R[ev & (R.corpus == "tuev")]; assert rep.recording.str.startswith("eval_").all()   # no evaluation file in training
    for a, b in zip(rep.tuev_file, rep.recording): par[find(code(b))] = find(code(a))
    cluster = lambda f: find(code(f)); shared = {cluster(f) for f in R.tuev_file[ev & (R.corpus == "tuar")]}
    with h5py.File(HERE / "cache" / "tuev.h5", "r") as H: files = [k for k in H if k.startswith("eval_")]
    out = set(rep.recording) | {f for f in files if cluster(f) in shared}
    return out, set(R.recording[~ev & (R.corpus == "tuar")].str.split("_").str[0]), cluster


def splits(fold=1, exclude=True):
    """-> dict rec -> (dataset, patient, split) with split in train / val / test / unused / excluded.
    exclude=False gives the full test sets, that is, the units predicted by scripts 04, 05, and 32.
    PhysioMotion is an external test corpus (all 30 subjects are test data)."""
    S = {}
    # TUAR
    with h5py.File(HERE / "cache" / "tuar.h5", "r") as H:
        recs = {k: (H[k].attrs["patient"], np.bitwise_or.reduce(H[k]["lab"][:].reshape(-1))) for k in H}
    pats = sorted({p for p, _ in recs.values()}); content = {p: 0 for p in pats}
    for p, u in recs.values():
        c = 3 if u & (1 << BIT["SHIV"]) else 2 if u & (1 << BIT["SEIZ"]) else 1 if u & (1 << BIT["CHEW"]) else 0
        content[p] = max(content[p], c)
    order = list(np.random.default_rng(SEED).permutation(pats)); order.sort(key=lambda p: -content[p])
    fold_of = {p: i % 5 + 1 for i, p in enumerate(order)}
    train = [p for p in order if fold_of[p] != fold]; val = set(train[i] for i in range(len(train)) if i % 7 == 3)
    for k, (p, _) in recs.items():
        S[k] = ("tuar", p, "test" if fold_of[p] == fold else "val" if p in val else "train")
    # TUEV
    with h5py.File(HERE / "cache" / "tuev.h5", "r") as H:
        recs = {k: (H[k].attrs["patient"], H[k].attrs["split"]) for k in H}
    tp = sorted({p for p, s in recs.values() if s == "train"})
    vp = set(np.random.default_rng(SEED).permutation(tp)[: max(1, int(0.15 * len(tp)))])
    for k, (p, s) in recs.items():
        S[k] = ("tuev", p, "test" if s == "eval" else "unused" if s != "train" else "val" if p in vp else "train")
    if exclude:
        files, pats_out, cluster = exclusions()
        for k, (ds, p, s) in list(S.items()):
            if s != "test": continue
            S[k] = (ds, p, "excluded" if p in pats_out else s) if ds == "tuar" else (ds, cluster(k), "excluded" if k in files else s)
    # PhysioMotion
    with h5py.File(HERE / "cache" / "pm.h5", "r") as H:
        recs = {k: H[k].attrs["patient"] for k in H}
    for k, p in recs.items(): S[k] = ("pm", p, "test")
    return S


def link_onsets(rec, t, gap=2):
    """TUEV discharges: windows that annotators placed on different derivations for one discharge start up to 0.2 s apart (label
    rate 10 Hz). Onsets of one recording that follow the previous onset within `gap` bins get the first onset of the group."""
    u = pd.DataFrame(dict(r=np.asarray(rec), t=np.asarray(t))); v = u.drop_duplicates().sort_values(["r", "t"])
    v["g"] = v.t.where((v.r != v.r.shift()) | (v.t - v.t.shift() > gap)).ffill().astype(np.int64)
    return u.merge(v, on=["r", "t"], how="left").g.values


if __name__ == "__main__":
    import collections
    S = splits(1); print(collections.Counter((d, s) for d, _, s in S.values()))
