"""v4.1: gradient boosting (HistGradientBoosting, scikit-learn) on the same events, features and split as rf_v41.py.
One model per source, class_weight=balanced, trained on train only. Parameters are chosen by NLL on val for
each source and seed (same rule as for the Kev epoch); test is not used for the choice.
python -X utf8 gb_v41.py [seed ...] (default 1 2 3) -> results/gb_v41_s<seed>_{val,test}.jsonl, results/gb_v41_selection.json"""
import json, os, sys, itertools
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier as HGB
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "experiment"))
from common import STAGES
GRID = [dict(learning_rate=l, max_iter=n, max_leaf_nodes=m, min_samples_leaf=k, l2_regularization=r)
        for l, n, m, k, r in itertools.product((0.03, 0.1), (100, 300), (4, 15), (5, 20), (0.0, 1.0))]
def make(g, s): return HGB(**g, max_features=0.5, early_stopping=False, class_weight="balanced", random_state=s)
ev = [json.loads(l) for l in open("data/events_v41_all.jsonl", encoding="utf-8")]
sel = {}
for seed in [int(x) for x in sys.argv[1:]] or [1, 2, 3]:
    out = []
    for src in sorted({e["source"] for e in ev}):
        sub = [e for e in ev if e["source"] == src]
        X = pd.DataFrame([e["features"] for e in sub]).fillna(-1).values.astype(float)
        y = np.array([e["label"] for e in sub]); sp = np.array([e["split"] for e in sub]); tr, va = sp == "train", sp == "val"
        best = None
        for g in GRID:
            c = make(g, seed).fit(X[tr], y[tr]); P = c.predict_proba(X[va]); ix = {k: i for i, k in enumerate(c.classes_)}
            nll = -np.mean([np.log(max(p[ix[t]], 1e-6)) if t in ix else np.log(1e-6) for p, t in zip(P, y[va])])
            if best is None or nll < best[0]: best = (nll, g, c)
        sel[f"{src} s{seed}"] = dict(val_nll=float(best[0]), **best[1]); c = best[2]
        for e, p in zip(sub, c.predict_proba(X)):
            if e["split"] == "train": continue
            pr = {k: 0.0 for k in STAGES}; pr.update({k: float(v) for k, v in zip(c.classes_, p)})
            out.append({"id": e["id"], "split": e["split"], "source": src, "label": e["label"], "pred": max(pr, key=pr.get), "p": pr})
    for s_ in ("val", "test"):
        with open(f"results/gb_v41_s{seed}_{s_}.jsonl", "w", encoding="utf-8") as f:
            for r in out:
                if r["split"] == s_: f.write(json.dumps(r) + "\n")
    print("GB seed", seed, {k: v for k, v in sel.items() if k.endswith(f"s{seed}")}, flush=True)
json.dump(sel, open("results/gb_v41_selection.json", "w"), indent=1)
