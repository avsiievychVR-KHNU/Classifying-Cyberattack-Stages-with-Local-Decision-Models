"""v4.1: 95 % CI of the Kev - RF difference for false alarms, hard CERT days, missed attacks and ECE (paired bootstrap, 2000 resamples).
Importing report_v41 recomputes the main report first. python bootstrap_v41.py"""
import numpy as np
from report_v41 import Y, H, SEEDS, preds, load_kev, load_rf, fitT, sm, ece, tst

conf = {"kev": {}, "rf": {}}
for s in SEEDS:
    P = load_kev(s)[0]; conf["kev"][s] = np.array([P[i].max() for i in tst])
    T = fitT(load_rf(s, "val")); Q = load_rf(s, "test")
    conf["rf"][s] = np.array([sm(np.log(Q[i] + 1e-4), T).max() for i in tst])

def stat(k, b, what):
    out = []
    for s in SEEDS:
        p, y = preds[k][s][b], Y[b]
        if what == "ECE": out.append(ece(conf[k][s][b], p == y))
        elif what == "missed attacks": out.append(np.mean(p[y != "none"] == "none"))
        else:
            m = (y == "none") & (H[b] if what == "hard CERT days" else True)
            out.append(np.mean(p[m] != "none"))
    return float(np.mean(out))

rng = np.random.default_rng(0); idx = [rng.integers(0, len(Y), len(Y)) for _ in range(2000)]; full = np.arange(len(Y))
print("\nKev - RF difference, mean over seeds [95 % CI]")
for w in ("false alarms", "hard CERT days", "missed attacks", "ECE"):
    lo, hi = np.percentile([stat("kev", b, w) - stat("rf", b, w) for b in idx], [2.5, 97.5])
    print(f"  {w:18} {stat('kev', full, w) - stat('rf', full, w):+.3f} [{lo:+.3f}; {hi:+.3f}]")
