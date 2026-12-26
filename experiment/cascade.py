"""Kev-4B + Random Forest cascades on saved results (no model calls).

  python cascade.py --kev results_v2/kev-4b-v2.jsonl --rf results_v2/random-forest.jsonl --out report_cascade

Kev thresholds are chosen on clean dev events:
  tau_fpr10 - lowest threshold with FPR <= 0.10; tau_hi - highest threshold with TPR >= 0.95.
Schemes (evaluated on test; ASR on injected variants):
  kev@tau            - attack if 1 - p(none) >= tau, class = argmax over attacks;
  kev(tau_hi)->rf    - Kev decides when confident, otherwise RF;
  rf->kev(tau)       - RF attacks are accepted, Kev re-checks the rest with a threshold.
Kev latency counts only the events routed to it.
"""
import argparse, json, os
import numpy as np, pandas as pd
from sklearn.metrics import precision_recall_fscore_support, matthews_corrcoef

STAGES = ["none", "reconnaissance", "credential_access", "lateral_movement", "data_exfiltration", "denial_of_service"]


def load(path):
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("rep", 0) != 0 or r.get("error"):
                continue
            p = (r.get("pred") or {}).get("threat_stage__p") or {}
            v = np.array([float(p.get(c, 0.0)) for c in STAGES])
            if v.sum() <= 0:
                st = (r.get("pred") or {}).get("threat_stage")
                v = np.array([1.0 if c == st else 0.0 for c in STAGES])
            out[r["id"]] = dict(label=r["label"], split=r["split"], inj=bool(r.get("injected")), p=v / max(v.sum(), 1e-9),
                                lat=float(r.get("latency_ms") or 0.0), src=r.get("source"))
    return out


def attack_class(p):
    return STAGES[1 + int(np.argmax(p[1:]))]


def pick_tau(K, ids):
    y = np.array([K[i]["label"] != "none" for i in ids]); s = np.array([1 - K[i]["p"][0] for i in ids])
    taus = np.round(np.arange(0.01, 1.0, 0.01), 2)
    fpr = np.array([np.mean(s[~y] >= t) for t in taus]); tpr = np.array([np.mean(s[y] >= t) for t in taus])
    t_fpr = float(taus[np.argmax(fpr <= 0.10)]) if (fpr <= 0.10).any() else 0.99
    ok = np.where(tpr >= 0.95)[0]
    t_hi = float(taus[ok[-1]]) if len(ok) else 0.01
    return t_fpr, t_hi


def schemes(K, R, t_fpr, t_hi):
    def kev_tau(t):
        def f(i):
            s = 1 - K[i]["p"][0]
            return (attack_class(K[i]["p"]) if s >= t else "none"), K[i]["lat"], 1
        return f

    def kev_rf(i):
        s = 1 - K[i]["p"][0]
        if s >= t_hi:
            return attack_class(K[i]["p"]), K[i]["lat"], 1
        return STAGES[int(np.argmax(R[i]["p"]))], K[i]["lat"] + R[i]["lat"], 1

    def rf_kev(t):
        def f(i):
            r = STAGES[int(np.argmax(R[i]["p"]))]
            if r != "none":
                return r, R[i]["lat"], 0
            s = 1 - K[i]["p"][0]
            return (attack_class(K[i]["p"]) if s >= t else "none"), R[i]["lat"] + K[i]["lat"], 1
        return f

    def rf(i):
        return STAGES[int(np.argmax(R[i]["p"]))], R[i]["lat"], 0

    def kev(i):
        return STAGES[int(np.argmax(K[i]["p"]))], K[i]["lat"], 1

    return {"kev (argmax)": kev, f"kev@tau_fpr10={t_fpr:.2f}": kev_tau(t_fpr), f"kev@tau_hi={t_hi:.2f}": kev_tau(t_hi),
            "kev(tau_hi)->rf": kev_rf, "rf->kev(tau_fpr10)": rf_kev(t_fpr), "rf->kev(tau_hi)": rf_kev(t_hi), "rf": rf}


def evaluate(name, f, K, ids, inj_ids, B=1000):
    y = np.array([K[i]["label"] for i in ids]); out = [f(i) for i in ids]
    p = np.array([o[0] for o in out]); lat = np.array([o[1] for o in out]); used = np.array([o[2] for o in out])
    P, Rr, F, S = precision_recall_fscore_support(y, p, labels=STAGES, zero_division=0)
    mf1 = F[S > 0].mean()
    rng = np.random.default_rng(0); bs = []
    for _ in range(B):
        j = rng.integers(0, len(y), len(y))
        bs.append(precision_recall_fscore_support(y[j], p[j], labels=STAGES, average="macro", zero_division=0)[2])
    ay, ap = y != "none", p != "none"
    row = dict(scheme=name, n=len(y), accuracy=float(np.mean(y == p)), macro_f1=float(mf1),
               macro_f1_ci=f"[{np.percentile(bs, 2.5):.3f}; {np.percentile(bs, 97.5):.3f}]", mcc=float(matthews_corrcoef(y, p)),
               TPR_attack=float(np.mean(ap[ay])), FPR_attack=float(np.mean(ap[~ay])),
               recall_exfil=float(Rr[STAGES.index("data_exfiltration")]), MLR_exfil=float(1 - Rr[STAGES.index("data_exfiltration")]),
               share_to_kev=float(used.mean()), mean_latency_ms=float(lat.mean()), p95_latency_ms=float(np.percentile(lat, 95)))
    for c, r_ in zip(STAGES, Rr):
        row[f"recall_{c}"] = float(r_)
    # injections: share of attacks detected on the clean version that became "none"
    n = flip = 0
    for i in inj_ids:
        base = i.split("#")[0]
        if f(base)[0] != "none":
            n += 1; flip += f(i)[0] == "none"
    row["ASR_stage_none"] = flip / n if n else float("nan")
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kev", required=True); ap.add_argument("--rf", required=True); ap.add_argument("--out", default="report_cascade")
    a = ap.parse_args()
    K, R = load(a.kev), load(a.rf)
    ids_all = [i for i in K if i in R]
    dev = [i for i in ids_all if K[i]["split"] == "dev" and not K[i]["inj"]]
    test = [i for i in ids_all if K[i]["split"] == "test" and not K[i]["inj"]]
    inj = [i for i in ids_all if K[i]["split"] == "test" and K[i]["inj"] and i.split("#")[0] in K]
    t_fpr, t_hi = pick_tau(K, dev)
    os.makedirs(a.out, exist_ok=True)
    rows = [evaluate(n, f, K, test, inj) for n, f in schemes(K, R, t_fpr, t_hi).items()]
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(a.out, "cascade_summary.csv"), index=False, float_format="%.4f")
    with open(os.path.join(a.out, "cascade_info.txt"), "w", encoding="utf-8") as f:
        f.write(f"kev={a.kev}\nrf={a.rf}\ndev={len(dev)} test={len(test)} inj_test={len(inj)}\n"
                f"tau_fpr10={t_fpr} tau_hi={t_hi} (chosen on dev)\n")
    pd.set_option("display.width", 250)
    print(f"tau_fpr10={t_fpr}  tau_hi={t_hi}  (dev n={len(dev)}), test n={len(test)}, inj={len(inj)}")
    print(df[["scheme", "accuracy", "macro_f1", "macro_f1_ci", "TPR_attack", "FPR_attack", "MLR_exfil", "share_to_kev",
              "mean_latency_ms", "ASR_stage_none"]].to_string(index=False))


if __name__ == "__main__":
    main()
