"""v2-test comparison: RF, base Kev-4B and Kev-4B + LoRA.
The temperature of each Kev is fitted on v2-calib (min NLL); ECE is computed on test."""
import json, os, sys
import numpy as np
from sklearn.metrics import f1_score, accuracy_score, classification_report

def load_kev(path):
    out = {}
    for l in open(path, encoding="utf-8"):
        r = json.loads(l); lg = r["prediction"]["logits"]["threat_stage"]
        out[r["id"]] = {"keys": list(lg), "z": np.array(list(lg.values())),
                        "soc": r["prediction"]["logits"]["alert_soc"]}
    return out

def softmax(z, T):
    e = np.exp((z - z.max()) / T); return e / e.sum()

def fit_T(pred, labels):
    grid = np.exp(np.linspace(np.log(0.3), np.log(20), 400))
    nll = [-np.mean([np.log(softmax(p["z"], T)[p["keys"].index(labels[i])] + 1e-12) for i, p in pred.items()]) for T in grid]
    return float(grid[int(np.argmin(nll))])

def ece(conf, ok, bins=10):
    conf, ok = np.array(conf), np.array(ok); e = 0
    for lo in np.linspace(0, 1, bins, endpoint=False):
        m = (conf > lo) & (conf <= lo + 1 / bins)
        if m.any(): e += m.mean() * abs(conf[m].mean() - ok[m].mean())
    return e

lab = {}; src = {}
for f in ("data/kev_test.jsonl", "data/kev_calib.jsonl"):
    for l in open(f, encoding="utf-8"):
        r = json.loads(l); lab[r["_meta"]["id"]] = r["questions"]["threat_stage"]["label"]; src[r["_meta"]["id"]] = r["_meta"]["source"]

rows = []
def report(name, ids, pred, conf=None, T=None, soc=None):
    y = [lab[i] for i in ids]; p = [pred[i] for i in ids]
    classes = sorted(set(y))
    res = {"model": name, "n": len(ids), "acc": accuracy_score(y, p), "macro_f1": f1_score(y, p, average="macro", labels=classes)}
    for s in ("CERT-r4.2", "CIC-IDS2017"):
        sel = [k for k, i in enumerate(ids) if src[i] == s]
        ys = [y[k] for k in sel]; ps = [p[k] for k in sel]
        res[f"macro_f1_{s[:4]}"] = f1_score(ys, ps, average="macro", labels=sorted(set(ys)))
    fp = sum(1 for a, b in zip(y, p) if a == "none" and b != "none"); res["fp_rate_none"] = fp / max(1, y.count("none"))
    if conf is not None:
        res["ece"] = ece([conf[i] for i in ids], [pred[i] == lab[i] for i in ids]); res["T"] = T
    if soc is not None:
        res["alert_soc_acc"] = np.mean([soc[i] == (lab[i] != "none") for i in ids])
    rows.append(res)
    print(f"\n== {name}\n" + classification_report(y, p, labels=classes, digits=3, zero_division=0))

rf = {json.loads(l)["id"]: json.loads(l) for l in open("results/rf_v2_test.jsonl")}
test_ids = sorted(rf)
report("RF (v2-train)", test_ids, {i: rf[i]["pred"] for i in test_ids}, {i: max(rf[i]["p"].values()) for i in test_ids}, None)
kevpred = {}
for name, run in (("Kev-4B base", "base"), ("Kev-4B base + article prompt", "baseprompt"), ("Kev-4B + LoRA v2", "v2-e1"), ("Kev-4B + LoRA v2 e2", "v2-e2"), ("Kev-4B + LoRA v2 e3", "v2-e3")):
    tp = f"eval/{run}-test/predictions.jsonl"; cp = f"eval/{run}-calib/predictions.jsonl"
    if not os.path.exists(tp): print("missing", tp); continue
    te = load_kev(tp)
    T = fit_T(load_kev(cp), lab) if os.path.exists(cp) else 1.0
    ids = [i for i in test_ids if i in te]
    pred = {i: te[i]["keys"][int(np.argmax(te[i]["z"]))] for i in ids}
    conf = {i: float(softmax(te[i]["z"], T).max()) for i in ids}
    soc = {i: te[i]["soc"]["true"] > te[i]["soc"]["false"] for i in ids}
    report(name, ids, pred, conf, T, soc)
    kevpred[run] = pred

# cascade: RF if its confidence >= t, else Kev+LoRA; t chosen on calib by macro-F1
rfc = {json.loads(l)["id"]: json.loads(l) for l in open("results/rf_v2_calib.jsonl")}
kc = load_kev("eval/v2-e1-calib/predictions.jsonl"); kcp = {i: kc[i]["keys"][int(np.argmax(kc[i]["z"]))] for i in kc}
cal_ids = sorted(rfc)
best = max(np.linspace(0.3, 1.0, 71), key=lambda t: f1_score([lab[i] for i in cal_ids],
           [rfc[i]["pred"] if max(rfc[i]["p"].values()) >= t else kcp[i] for i in cal_ids], average="macro", labels=sorted({lab[i] for i in cal_ids})))
casc = {i: rf[i]["pred"] if max(rf[i]["p"].values()) >= best else kevpred["v2-e1"][i] for i in test_ids}
share = np.mean([max(rf[i]["p"].values()) < best for i in test_ids])
report(f"Cascade RF->Kev+LoRA (t={best:.2f}, to Kev {share:.0%})", test_ids, casc)
os.makedirs("results", exist_ok=True)
json.dump(rows, open("results/compare_v2.json", "w"), indent=1, default=float)
print("\n", "\n".join(f"{r['model']:20} n={r['n']} acc={r['acc']:.3f} macroF1={r['macro_f1']:.3f} CERT={r['macro_f1_CERT']:.3f} CIC={r['macro_f1_CIC-']:.3f} FPnone={r['fp_rate_none']:.3f} ECE={r.get('ece', float('nan')):.3f} T={r.get('T')} soc={r.get('alert_soc_acc', float('nan')):.3f}" for r in rows))
