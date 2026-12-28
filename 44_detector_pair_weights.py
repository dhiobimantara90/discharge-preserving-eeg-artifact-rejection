"""44_detector_pair_weights.py -- Joint detectors and detector pair at the same weight w in every fold (Table S15). OUT results/detector_pair_weights.csv"""
import sys; from pathlib import Path; H = Path(__file__).resolve().parent; WS = [0.0, 0.25, 0.5, 1.0, 2.0]
if len(sys.argv) < 2:                                                                                                    # all weights, then one file
    import subprocess, pandas as pd; [subprocess.run([sys.executable, __file__, str(w)], check=True) for w in WS]
    pd.concat([pd.read_csv(H / f"pair_cache/weight_{w}.csv") for w in WS]).to_csv(H / "results/detector_pair_weights.csv", index=False); sys.exit()
w = float(sys.argv[1])
t = (H / "43_detector_pair.py").read_text(encoding="utf-8"); t = t[: t.index("with ThreadPoolExecutor(3)")]
a = "w2 = max(Jw, key=Jw.get) if FW is None else FW; wj = float(W[(ar, f)])"; assert t.count(a) == 1
t = t.replace(a, f"w2 = {w}; wj = {w}; JV.append((ar, f, Jw))").replace("FOLDS = range(1, 6)", "FOLDS = range(1, 6); JV = []")
g = dict(__name__="m", __file__=str(H / "43_detector_pair.py")); exec(t, g); R = []
for f in range(1, 6): R += g["fold"](f)[0]
import pandas as pd; R = pd.DataFrame(R); R = R[R.model != "TUAR-only"]; R["w"] = w; R.to_csv(H / f"pair_cache/weight_{w}.csv", index=False)
if w == 0: print(pd.DataFrame([dict(arch=a, fold=f, **{f"J{k}": v for k, v in j.items()}) for a, f, j in g["JV"]]).round(4).to_string())
