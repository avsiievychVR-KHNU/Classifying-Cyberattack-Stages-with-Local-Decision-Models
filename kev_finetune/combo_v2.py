"""Picks a scheme separately for CERT and CIC on v2-calib (RF, Kev+LoRA, RF->Kev cascades with a threshold)
and applies it to v2-test."""
import json, os
import numpy as np
from sklearn.metrics import f1_score, accuracy_score

lab, src = {}, {}
for f in ("data/kev_test.jsonl", "data/kev_calib.jsonl"):
    for l in open(f, encoding="utf-8"):
        r = json.loads(l); lab[r["_meta"]["id"]] = r["questions"]["threat_stage"]["label"]; src[r["_meta"]["id"]] = r["_meta"]["source"]

def rf(split):
    d = {}
    for l in open(f"results/rf_v2_{split}.jsonl"):
        r = json.loads(l); d[r["id"]] = (r["pred"], max(r["p"].values()))
    return d

def kev(run, split):
    d = {}
    for l in open(f"eval/{run}-{split}/predictions.jsonl", encoding="utf-8"):
        r = json.loads(l); lg = r["prediction"]["logits"]["threat_stage"]; d[r["id"]] = max(lg, key=lg.get)
    return d

runs = [r for r in ("v2-e1", "v2-e2", "v2-e3") if os.path.exists(f"eval/{r}-test/predictions.jsonl") and os.path.exists(f"eval/{r}-calib/predictions.jsonl")]
def candidates(split):
    R = rf(split); c = {"RF": {i: v[0] for i, v in R.items()}}
    for run in runs:
        K = kev(run, split); c[run] = K
        for t in np.round(np.arange(0.4, 1.0001, 0.05), 2):
            c[f"RF->{run}@{t}"] = {i: (R[i][0] if R[i][1] >= t else K[i]) for i in R}
    return c

def mf1(ids, pred):
    y = [lab[i] for i in ids]; return f1_score(y, [pred[i] for i in ids], average="macro", labels=sorted(set(y)))

cal, tst = candidates("calib"), candidates("test")
final, out = {}, []
for s in ("CERT-r4.2", "CIC-IDS2017"):
    ci = [i for i in cal["RF"] if src[i] == s]; ti = [i for i in tst["RF"] if src[i] == s]
    Rc = rf("calib")
    def kev_share(name):  # share of events sent to Kev (less is cheaper); tie-break at equal macro-F1
        if name == "RF": return 0.0
        if "@" not in name: return 1.0
        t = float(name.split("@")[1]); return float(np.mean([Rc[i][1] < t for i in ci]))
    scores = sorted(((round(mf1(ci, p), 4), -kev_share(name), name) for name, p in cal.items()), reverse=True)
    best = scores[0][2]
    out.append(f"{s}: chosen on calib {best} (calib macro-F1 {scores[0][0]:.3f}, to Kev {-scores[0][1]:.0%} calib); test: {best} {mf1(ti, tst[best]):.3f}, RF {mf1(ti, tst['RF']):.3f}, "
               + ", ".join(f"{r} {mf1(ti, tst[r]):.3f}" for r in runs))
    for i in ti: final[i] = tst[best][i]
ids = sorted(final); y = [lab[i] for i in ids]
out.append(f"Per-source combination on v2-test: acc {accuracy_score(y, [final[i] for i in ids]):.3f}, macro-F1 {mf1(ids, final):.3f} "
           f"(RF {mf1(ids, tst['RF']):.3f}; " + ", ".join(f"{r} {mf1(ids, tst[r]):.3f}" for r in runs) + ")")
print("\n".join(out)); open("results/combo_v2.txt", "w", encoding="utf-8").write("\n".join(out) + "\n")
