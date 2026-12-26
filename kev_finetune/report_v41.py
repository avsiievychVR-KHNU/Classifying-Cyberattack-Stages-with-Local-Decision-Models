"""v4.1 report (test n = 534; everything that is chosen is chosen on val, n = 232).
Kev+LoRA: epoch and temperature T from eval/v41_selection.json (chosen in Colab by NLL on val); predictions in eval/v41-s<seed>-<epoch>-test.
RF: rf_v41.py, seeds 1-5 (seeds 1-3 are paired with Kev for the bootstrap); the RF temperature for ECE is fitted on val the same way.
Simple baselines: CERT - rule "USB habit today" unusual or more than usual (usb_habit >= 3) -> data_exfiltration, else none;
CIC - depth-2 decision tree "attack or benign" on the RF features (trained on train).
Simple baselines do not give the attack type, so only attack-or-benign metrics and CERT without lateral are computed for them.
Paired bootstrap (2000 test resamples): difference of the mean over seeds 1-3. Output: results/report_v41.txt, results/report_v41.json.
python report_v41.py [seed ...]  (default 1 2 3; fewer for a check on partial data)"""
import json, sys
import numpy as np, pandas as pd
from sklearn.tree import DecisionTreeClassifier

K6 = ["none", "reconnaissance", "credential_access", "lateral_movement", "data_exfiltration", "denial_of_service"]
LAT = "lateral_movement"
SEEDS = [int(x) for x in sys.argv[1:]] or [1, 2, 3]; RF_ALL = [1, 2, 3, 4, 5]
ev = {e["id"]: e for e in map(json.loads, open("data/events_v41_all.jsonl", encoding="utf-8"))}
tst = sorted(i for i, e in ev.items() if e["split"] == "test"); val = sorted(i for i, e in ev.items() if e["split"] == "val")
assert len(tst) == 534 and len(val) == 232
lab = {i: e["label"] for i, e in ev.items()}; src = {i: e["source"][:4] for i, e in ev.items()}
hard = {i: e["source"][:4] == "CERT" and (e["features"]["usb"] > 0 or e["features"]["after_logon"] > 0) for i, e in ev.items()}
sel = json.load(open("eval/v41_selection.json", encoding="utf-8"))

def sm(z, T): z = np.asarray(z, float) / T; e = np.exp(z - z.max()); return e / e.sum()
def load_kev(s):
    e = sel[str(s)]["epoch"]; T = sel[str(s)]["T"]; P = {}
    for l in open(f"eval/v41-s{s}-{e}-test/predictions.jsonl", encoding="utf-8"):
        r = json.loads(l); g = r["prediction"]["logits"]["threat_stage"]; P[r["id"]] = sm([g[k] for k in K6], T)
    assert sorted(P) == tst, f"seed {s}: {len(P)} predictions of {len(tst)} or other ids"
    return P, e, T
def load_rf(s, sp):
    return {r["id"]: np.array([r["p"][k] for k in K6]) for r in map(json.loads, open(f"results/rf_v41_s{s}_{sp}.jsonl"))}
def fitT(P):  # temperature for RF probabilities by NLL on val (as for Kev)
    g = np.exp(np.linspace(np.log(0.05), np.log(20), 400)); L = {i: np.log(p + 1e-4) for i, p in P.items()}
    return float(g[np.argmin([-np.mean([np.log(sm(z, t)[K6.index(lab[i])]) for i, z in L.items()]) for t in g])])

def f1s(y, p, labels):  # per-class F1 (fast, for the bootstrap)
    out = []
    for c in labels:
        tp = np.sum((y == c) & (p == c)); fp = np.sum((y != c) & (p == c)); fn = np.sum((y == c) & (p != c))
        out.append(2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0)
    return np.array(out)
def mf1(y, p): return float(np.mean(f1s(y, p, sorted(set(y)))))
def ece(conf, ok, b=10):
    e = 0
    for lo in np.linspace(0, 1, b, endpoint=False):
        m = (conf > lo) & (conf <= lo + 1 / b)
        if m.any(): e += m.mean() * abs(conf[m].mean() - ok[m].mean())
    return float(e)

Y = np.array([lab[i] for i in tst]); S = np.array([src[i] for i in tst]); H = np.array([hard[i] for i in tst])
SUB = {"all": np.ones(len(Y), bool), "5": Y != LAT, "CERT": S == "CERT", "CIC": S == "CIC-", "CERT5": (S == "CERT") & (Y != LAT)}
def metrics(p, conf=None):
    none = Y == "none"; att = ~none
    m = dict(acc=float(np.mean(p == Y)), f1=mf1(Y, p), f1_5=mf1(Y[SUB["5"]], p[SUB["5"]]),
             f1_cert=mf1(Y[SUB["CERT"]], p[SUB["CERT"]]), f1_cert5=mf1(Y[SUB["CERT5"]], p[SUB["CERT5"]]), f1_cic=mf1(Y[SUB["CIC"]], p[SUB["CIC"]]),
             fp=float(np.mean(p[none] != "none")), fp_cert=float(np.mean(p[none & SUB["CERT"]] != "none")), fp_cic=float(np.mean(p[none & SUB["CIC"]] != "none")),
             fp_hard=float(np.mean(p[none & H] != "none")), miss=float(np.mean(p[att] == "none")),
             miss_cert=float(np.mean(p[att & SUB["CERT"]] == "none")), miss_cic=float(np.mean(p[att & SUB["CIC"]] == "none")),
             lat=f"{int(np.sum((Y == LAT) & (p == LAT)))}/{int(np.sum(Y == LAT))}, false {int(np.sum((Y != LAT) & (p == LAT)))}")
    for c in K6[1:]: m["F1 " + c] = float(f1s(Y, p, [c])[0])
    if conf is not None: m["ece"] = ece(conf, p == Y)
    return m

res, preds = {"kev": {}, "rf": {}, "base": {}}, {"kev": {}, "rf": {}, "base": {}}; log = []
for s in SEEDS:
    P, e, T = load_kev(s); p = np.array([K6[int(P[i].argmax())] for i in tst])
    res["kev"][s] = metrics(p, np.array([P[i].max() for i in tst])); preds["kev"][s] = p
    log.append(f"Kev seed {s}: epoch {e}, T {T:.2f} (from v41_selection.json)")
for s in RF_ALL:
    Rv, Rt = load_rf(s, "val"), load_rf(s, "test"); assert sorted(Rt) == tst and sorted(Rv) == val
    T = fitT(Rv); p = np.array([K6[int(Rt[i].argmax())] for i in tst])
    res["rf"][s] = metrics(p, np.array([sm(np.log(Rt[i] + 1e-4), T).max() for i in tst])); res["rf"][s]["T"] = T; preds["rf"][s] = p
# simple baselines (deterministic)
cic_tr = [e for e in ev.values() if e["source"][:3] == "CIC" and e["split"] == "train"]
tree = DecisionTreeClassifier(max_depth=2, class_weight="balanced", random_state=0).fit(
    pd.DataFrame([e["features"] for e in cic_tr]).fillna(-1).values, [e["label"] != "none" for e in cic_tr])
cols = list(pd.DataFrame([e["features"] for e in cic_tr]).columns)
def base(i):
    e = ev[i]
    if e["source"][:4] == "CERT": return "data_exfiltration" if e["features"]["usb_habit"] >= 3 else "none"
    return "attack" if tree.predict(pd.DataFrame([e["features"]])[cols].fillna(-1).values)[0] else "none"
pb = np.array([base(i) for i in tst]); m = metrics(pb)
res["base"][0] = {k: m[k] for k in ("f1_cert5", "F1 data_exfiltration", "fp", "fp_cert", "fp_hard", "fp_cic", "miss", "miss_cert", "miss_cic")}
res["base"][0]["lat"] = "-"
for s in SEEDS: preds["base"][s] = pb

rng = np.random.default_rng(0); B = 2000; boot = {}
def mean_f(k, b, sub):
    idx = b[sub[b]]; return np.mean([mf1(Y[idx], preds[k][s][idx]) for s in SEEDS])
PAIRS = {"f1_5": ["Kev - RF"], "f1_cert": ["Kev - RF"], "f1_cert5": ["Kev - RF", "Kev - simple", "RF - simple"], "f1_cic": ["Kev - RF"], "f1": ["Kev - RF"]}
SUBN = {"f1_5": "5", "f1_cert": "CERT", "f1_cert5": "CERT5", "f1_cic": "CIC", "f1": "all"}
pair = {"Kev - RF": ("kev", "rf"), "Kev - simple": ("kev", "base"), "RF - simple": ("rf", "base")}
for name, ks in PAIRS.items():
    sub = SUB[SUBN[name]]; d = {k: [] for k in ks}
    for _ in range(B):
        b = rng.integers(0, len(Y), len(Y))
        for k in ks: d[k].append(mean_f(pair[k][0], b, sub) - mean_f(pair[k][1], b, sub))
    allb = np.arange(len(Y))
    boot[name] = {k: (mean_f(pair[k][0], allb, sub) - mean_f(pair[k][1], allb, sub), *np.percentile(v, [2.5, 97.5]), float(np.mean(np.array(v) > 0))) for k, v in d.items()}

def ms(k, key, ss):
    v = [res[k][s][key] for s in ss]; return f"{np.mean(v):.3f} ± {np.std(v, ddof=1):.3f}" if len(v) > 1 else f"{v[0]:.3f}"
rows = [("acc", "Accuracy"), ("f1", "Macro-F1, 6 classes"), ("f1_5", "Macro-F1, 5 classes (main)"), ("f1_cert", "Macro-F1 CERT"),
        ("f1_cert5", "Macro-F1 CERT w/o lateral"), ("f1_cic", "Macro-F1 CIC")] + [("F1 " + c, "F1 " + c) for c in K6[1:]] + [
        ("fp", "False alarms, all benign"), ("fp_cert", "False alarms CERT"), ("fp_hard", "False alarms, hard CERT days"),
        ("fp_cic", "False alarms CIC"), ("miss", "Missed attacks, all"), ("miss_cert", "Missed attacks CERT"), ("miss_cic", "Missed attacks CIC"), ("ece", "ECE (after temperature)")]
cols_ = (("kev", SEEDS, f"Kev+LoRA s{','.join(map(str, SEEDS))}"), ("rf", SEEDS, f"RF s{','.join(map(str, SEEDS))}"), ("rf", RF_ALL, "RF 5 seeds"), ("base", [0], "Simple rule"))
out = [f"v4.1 test: n = {len(Y)} (CERT {int(SUB['CERT'].sum())}, CIC {int(SUB['CIC'].sum())}); classes: " +
       ", ".join(f"{c} {int(np.sum(Y == c))}" for c in K6), f"Hard benign CERT days in test: {int(np.sum(H & (Y == 'none')))}", ""] + log + [""]
out.append(f"{'Metric':34} | " + " | ".join(f"{c[2]:16}" for c in cols_))
for key, name in rows:
    out.append(f"{name:34} | " + " | ".join(f"{(ms(k, key, ss) if key in res[k][ss[0]] else '-'):16}" for k, ss, _ in cols_))
out.append(f"{'lateral: found / false':34} | " + " | ".join(f"{res[k][ss[0]]['lat']:16}" for k, ss, _ in cols_))
out.append("\nPer seed:")
for k, ss in (("kev", SEEDS), ("rf", RF_ALL)):
    for s in ss:
        r = res[k][s]; out.append(f"  {k} s{s}: " + ", ".join(f"{x}={r[x]:.3f}" for x in ("acc", "f1_5", "f1_cert", "f1_cic", "fp", "miss", "ece")) + f", lateral {r['lat']}")
out.append(f"\nPaired bootstrap ({B}), macro-F1 difference of the mean over seeds {SEEDS} (RF on the same seeds): point [95 % CI], P(>0)")
for name, d in boot.items():
    for k, (pt, lo, hi, p) in d.items(): out.append(f"  {name:8} {k:13}: {pt:+.3f} [{lo:+.3f}; {hi:+.3f}], P={p:.2f}")
txt = "\n".join(out); print(txt)
open("results/report_v41.txt", "w", encoding="utf-8").write(txt)
json.dump({"res": {k: {str(s): v for s, v in d.items()} for k, d in res.items()}, "boot": boot, "seeds": SEEDS},
          open("results/report_v41.json", "w", encoding="utf-8"), indent=1, default=float, ensure_ascii=False)
