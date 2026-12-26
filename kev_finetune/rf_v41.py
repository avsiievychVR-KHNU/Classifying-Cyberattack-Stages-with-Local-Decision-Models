"""v4.1: RF on data/events_v41_all.jsonl (same features as in the Kev text; CIC without src_internal).
As in the article and v3: 300 trees, class_weight=balanced, one forest per source; trained on train only.
python rf_v41.py [seed ...]  (default 1 2 3 4 5) -> results/rf_v41_s<seed>_{val,test}.jsonl with class probabilities."""
import json, os, sys
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "experiment"))
from common import STAGES

ev = [json.loads(l) for l in open("data/events_v41_all.jsonl", encoding="utf-8")]
os.makedirs("results", exist_ok=True)
for seed in [int(x) for x in sys.argv[1:]] or [1, 2, 3, 4, 5]:
    out = []
    for src in sorted({e["source"] for e in ev}):
        sub = [e for e in ev if e["source"] == src]
        X = pd.DataFrame([e["features"] for e in sub]).fillna(-1).values
        y = np.array([e["label"] for e in sub]); tr = np.array([e["split"] == "train" for e in sub])
        clf = RandomForestClassifier(n_estimators=300, random_state=seed, class_weight="balanced", n_jobs=2).fit(X[tr], y[tr])
        for e, p in zip(sub, clf.predict_proba(X)):
            if e["split"] == "train": continue
            pr = {c: 0.0 for c in STAGES}; pr.update({c: float(v) for c, v in zip(clf.classes_, p)})
            out.append({"id": e["id"], "split": e["split"], "source": src, "label": e["label"], "pred": max(pr, key=pr.get), "p": pr})
    for sp in ("val", "test"):
        with open(f"results/rf_v41_s{seed}_{sp}.jsonl", "w", encoding="utf-8") as f:
            for r in out:
                if r["split"] == sp: f.write(json.dumps(r) + "\n")
    print("RF seed", seed, "done")
