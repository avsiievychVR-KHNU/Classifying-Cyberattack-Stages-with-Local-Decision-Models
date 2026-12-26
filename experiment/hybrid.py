"""Hybrids on saved decision-model outputs (no new LLM calls).

  <m>+cal : logistic regression on dev over the model log p(c|x) and a dataset indicator.
  rf+<m>  : Random Forest on event features + 6 model probabilities (trained on dev).

  python hybrid.py --events data/cert_events.jsonl data/cic_events.jsonl --model-results results/kev-4b.jsonl --outdir results_v2
"""
import argparse, os, time
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from common import read_jsonl, write_jsonl, STAGES


def probs(r):
    p = (r.get("pred") or {}).get("threat_stage__p") or {}
    v = np.array([float(p.get(c, 0.0)) for c in STAGES])
    return v / v.sum() if v.sum() > 0 else np.full(len(STAGES), 1 / len(STAGES))


def out_rec(r, name, pr, dt):
    stage = max(pr, key=pr.get)
    pred = {"threat_stage": stage, "threat_stage__p": pr, "alert_soc": stage != "none", "isolate_host": None}
    return dict(id=r["id"], rep=0, model=name, kind="hybrid", label=r["label"], source=r["source"], split=r["split"],
                injected=r.get("injected", False), latency_ms=(r.get("latency_ms") or 0) + dt, pred=pred)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--events", nargs="+", required=True)
    ap.add_argument("--model-results", required=True, help="results\\<model>.jsonl (rep 0 is used)")
    ap.add_argument("--outdir", default="results_v2")
    ap.add_argument("--drop", nargs="*", default=[], help="features to hide from RF")
    a = ap.parse_args()
    ev = {e["id"]: e for f in a.events for e in read_jsonl(f)}
    R = [r for r in read_jsonl(a.model_results) if r.get("rep", 0) == 0 and not r.get("error")]
    m = R[0]["model"]
    os.makedirs(a.outdir, exist_ok=True)
    src_list = sorted({e["source"] for e in ev.values()})

    # 1) calibration
    def xcal(r):
        return np.r_[np.log(probs(r) + 1e-6), [float(r["source"] == s) for s in src_list]]
    tr = [r for r in R if r["split"] == "dev" and not r.get("injected")]
    lr = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced").fit([xcal(r) for r in tr], [r["label"] for r in tr])
    cal = []
    for r in R:
        t = time.perf_counter(); p = lr.predict_proba([xcal(r)])[0]; dt = (time.perf_counter() - t) * 1000
        pr = {c: 0.0 for c in STAGES}; pr.update({c: float(v) for c, v in zip(lr.classes_, p)})
        cal.append(out_rec(r, m + "+cal", pr, dt))
    write_jsonl(os.path.join(a.outdir, f"{m}+cal.jsonl"), cal)

    # 2) RF on features + model probabilities, per dataset (as in baseline_ml)
    hyb = []
    for src in src_list:
        sub = [r for r in R if r["source"] == src]
        F = pd.DataFrame([ev[r["id"].split("#")[0]]["features"] for r in sub]).drop(columns=a.drop, errors="ignore").fillna(-1).values
        X = np.c_[F, [probs(r) for r in sub]]
        dev = np.array([r["split"] == "dev" and not r.get("injected") for r in sub])
        clf = RandomForestClassifier(n_estimators=300, random_state=42, class_weight="balanced").fit(X[dev], np.array([r["label"] for r in sub])[dev])
        t = time.perf_counter(); P = clf.predict_proba(X); dt = (time.perf_counter() - t) * 1000 / len(sub)
        for r, p in zip(sub, P):
            pr = {c: 0.0 for c in STAGES}; pr.update({c: float(v) for c, v in zip(clf.classes_, p)})
            hyb.append(out_rec(r, "rf+" + m, pr, dt))
    write_jsonl(os.path.join(a.outdir, f"rf+{m}.jsonl"), hyb)
    print("done:", m + "+cal", "rf+" + m, "->", a.outdir)


if __name__ == "__main__":
    main()
