"""Paired bootstrap on v2-test: 95 % CI of macro-F1 for RF and Kev+LoRA and of their difference.

  python bootstrap_v2.py [run ...]   (default v2-e1 v2-e2 v2-e3)"""
import json, sys
import numpy as np
from sklearn.metrics import f1_score

runs = sys.argv[1:] or ["v2-e1", "v2-e2", "v2-e3"]
lab, src = {}, {}
for l in open("data/kev_test.jsonl", encoding="utf-8"):
    r = json.loads(l); lab[r["_meta"]["id"]] = r["questions"]["threat_stage"]["label"]; src[r["_meta"]["id"]] = r["_meta"]["source"]
rf = {json.loads(l)["id"]: json.loads(l)["pred"] for l in open("results/rf_v2_test.jsonl")}
ids = sorted(rf)
models = {"RF": rf}
for run in runs:
    p = {}
    for l in open(f"eval/{run}-test/predictions.jsonl", encoding="utf-8"):
        r = json.loads(l); pr = r["prediction"]["probabilities"]["threat_stage"]; p[r["id"]] = max(pr, key=pr.get)
    models[run] = p
y = np.array([lab[i] for i in ids]); s = np.array([src[i][:4] for i in ids])
P = {m: np.array([models[m][i] for i in ids]) for m in models}
subsets = {"all": np.ones(len(ids), bool), "no_lateral": y != "lateral_movement", "CERT": s == "CERT", "CIC": s == "CIC-"}

def mf1(yy, pp):
    return f1_score(yy, pp, average="macro", labels=sorted(set(yy)), zero_division=0)

rng = np.random.default_rng(0); B = 2000
out = {}
for name, m in subsets.items():
    idx = np.where(m)[0]
    pt = {k: mf1(y[idx], v[idx]) for k, v in P.items()}
    bs = {k: [] for k in P}
    for _ in range(B):
        b = rng.choice(idx, len(idx), replace=True)
        for k, v in P.items(): bs[k].append(mf1(y[b], v[b]))
    bs = {k: np.array(v) for k, v in bs.items()}
    out[name] = {}
    print(f"\n== {name} (n={len(idx)})")
    for k in P:
        lo, hi = np.percentile(bs[k], [2.5, 97.5])
        line = f"  {k:7} macro-F1 {pt[k]:.3f} [{lo:.3f}; {hi:.3f}]"
        rec = {"f1": pt[k], "ci": [lo, hi]}
        if k != "RF":
            d = bs[k] - bs["RF"]; dlo, dhi = np.percentile(d, [2.5, 97.5])
            line += f"   diff vs RF {pt[k]-pt['RF']:+.3f} [{dlo:+.3f}; {dhi:+.3f}], P(Kev>RF)={np.mean(d>0):.2f}"
            rec.update(diff=pt[k] - pt["RF"], diff_ci=[dlo, dhi], p_better=float(np.mean(d > 0)))
        print(line); out[name][k] = rec
json.dump(out, open("results/bootstrap_v2.json", "w"), indent=1, default=float)
