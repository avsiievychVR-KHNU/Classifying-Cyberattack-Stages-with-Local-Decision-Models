"""Kev+LoRA vs RF vs gradient boosting (gb_v41.py) on the v4.1 test, seeds 1-3. Metrics and loaders come from report_v41.py.
python -X utf8 report_gb_v41.py -> results/report_gb_v41.{txt,json}. Does not change report_v41.*."""
import json, numpy as np
code = open("report_v41.py", encoding="utf-8").read().split("rng = np.random")[0]
exec(code)
def load(k, s, sp): return {r["id"]: np.array([r["p"][c] for c in K6]) for r in map(json.loads, open(f"results/{k}_v41_s{s}_{sp}.jsonl"))}
SEEDS = [1, 2, 3]; conf = {"kev": {}, "rf": {}, "gb": {}}; res["gb"] = {}; preds["gb"] = {}
for s in SEEDS:
    P, _, _ = load_kev(s); conf["kev"][s] = np.array([P[i].max() for i in tst])
    for k in ("rf", "gb"):
        V, Q = load(k, s, "val"), load(k, s, "test"); assert sorted(Q) == tst and sorted(V) == val
        T = fitT(V); conf[k][s] = np.array([sm(np.log(Q[i] + 1e-4), T).max() for i in tst])
        if k == "gb": preds[k][s] = np.array([K6[int(Q[i].argmax())] for i in tst]); res[k][s] = metrics(preds[k][s], conf[k][s])
KEYS = ["f1_5", "f1", "f1_cert5", "f1_cic", "fp", "fp_cert", "fp_hard", "fp_cic", "miss", "miss_cert", "miss_cic", "ece"] + ["F1 " + c for c in K6[1:]]
out = [f"{'Metric':26} | " + " | ".join(f"{k:15}" for k in ("kev", "rf", "gb"))]
for q in KEYS: out.append(f"{q:26} | " + " | ".join(f"{np.mean([res[k][s][q] for s in SEEDS]):.3f} ± {np.std([res[k][s][q] for s in SEEDS], ddof=1):.3f}" for k in ("kev", "rf", "gb")))
for k in ("kev", "rf", "gb"): out.append(f"{k}: " + "; ".join(f"s{s} f1_5={res[k][s]['f1_5']:.3f} lateral {res[k][s]['lat']}" for s in SEEDS))
none = Y == "none"
def st(k, q, b):
    v = []
    for s in SEEDS:
        p = preds[k][s][b]; y = Y[b]; n = none[b]
        if q in ("f1", "f1_5", "f1_cert5", "f1_cic"):
            m = SUB[{"f1": "all", "f1_5": "5", "f1_cert5": "CERT5", "f1_cic": "CIC"}[q]][b]; v.append(mf1(y[m], p[m]))
        elif q == "fp": v.append(np.mean(p[n] != "none"))
        elif q == "miss": v.append(np.mean(p[~n] == "none"))
        else: v.append(ece(conf[k][s][b], p == y))
    return np.mean(v)
Q = ["f1_5", "f1", "f1_cert5", "f1_cic", "fp", "miss", "ece"]; PR = [("kev", "rf"), ("kev", "gb"), ("gb", "rf")]
rng = np.random.default_rng(0); D = {(a, b, q): [] for a, b in PR for q in Q}
for _ in range(2000):
    b = rng.integers(0, len(Y), len(Y)); c = {(k, q): st(k, q, b) for k in ("kev", "rf", "gb") for q in Q}
    for x, z in PR:
        for q in Q: D[x, z, q].append(c[x, q] - c[z, q])
al = np.arange(len(Y)); out.append("\nPaired bootstrap (2000), difference of means over seeds 1-3, 95 % CI"); J = {}
for (x, z, q), v in D.items():
    pt = st(x, q, al) - st(z, q, al); lo, hi = np.percentile(v, [2.5, 97.5]); J[f"{x}-{z} {q}"] = [float(pt), float(lo), float(hi)]
    out.append(f"  {x}-{z} {q:9}: {pt:+.3f} [{lo:+.3f}; {hi:+.3f}]")
t = "\n".join(out); print(t); open("results/report_gb_v41.txt", "w", encoding="utf-8").write(t)
json.dump({"res": {k: {str(s): v for s, v in res[k].items()} for k in ("kev", "rf", "gb")}, "boot": J}, open("results/report_gb_v41.json", "w", encoding="utf-8"), indent=1, default=float, ensure_ascii=False)
