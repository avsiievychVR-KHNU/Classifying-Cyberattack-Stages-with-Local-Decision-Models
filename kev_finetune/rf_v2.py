"""Random Forest (as in baseline_ml.py) on v2-train; calib and test predictions -> results/rf_v2_*.jsonl."""
import json, os, sys
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, accuracy_score
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "experiment"))
from common import STAGES

ev = [json.loads(l) for f in ("data/cert_events_v2.jsonl", "data/cic_events_v2.jsonl") for l in open(f, encoding="utf-8")]
os.makedirs("results", exist_ok=True)
out = []
for src in sorted({e["source"] for e in ev}):
    sub = [e for e in ev if e["source"] == src]
    X = pd.DataFrame([e["features"] for e in sub]).fillna(-1).values
    y = np.array([e["label"] for e in sub]); tr = np.array([e["split"] == "train" for e in sub])
    clf = RandomForestClassifier(n_estimators=300, random_state=42, class_weight="balanced", n_jobs=4).fit(X[tr], y[tr])
    P = clf.predict_proba(X)
    for e, p in zip(sub, P):
        if e["split"] not in ("test", "calib"): continue
        pr = {c: 0.0 for c in STAGES}; pr.update({c: float(v) for c, v in zip(clf.classes_, p)})
        out.append({"id": e["id"], "split": e["split"], "source": src, "label": e["label"], "pred": max(pr, key=pr.get), "p": pr})
with open("results/rf_v2_calib.jsonl", "w", encoding="utf-8") as f:
    for r in out:
        if r["split"] == "calib": f.write(json.dumps(r) + "\n")
out = [r for r in out if r["split"] == "test"]
with open("results/rf_v2_test.jsonl", "w", encoding="utf-8") as f:
    for r in out: f.write(json.dumps(r) + "\n")
y = [r["label"] for r in out]; p = [r["pred"] for r in out]
print("RF v2-test: n", len(out), "acc %.3f" % accuracy_score(y, p), "macro-F1 %.3f" % f1_score(y, p, average="macro", labels=sorted(set(y))))
for src in ("CERT-r4.2", "CIC-IDS2017"):
    ys = [r["label"] for r in out if r["source"] == src]; ps = [r["pred"] for r in out if r["source"] == src]
    print(" ", src, "acc %.3f macro-F1 %.3f" % (accuracy_score(ys, ps), f1_score(ys, ps, average="macro", labels=sorted(set(ys)))))
