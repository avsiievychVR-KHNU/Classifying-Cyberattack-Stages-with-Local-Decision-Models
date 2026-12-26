"""Rules (Sigma-like) and Random Forest on numeric event features.
RF is trained on dev and evaluated on test.

  python baseline_ml.py --events data/cert_events.jsonl data/cic_events.jsonl --outdir results
"""
import argparse, os, time
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from common import read_jsonl, write_jsonl, STAGES


def rules(f, src):
    if src == "CIC-IDS2017":
        if f["n_dport"] >= 50 and f["tiny_frac"] > 0.7:
            return "reconnaissance"
        if f["top_port"] in (21, 22) and f["n_flows"] >= 20:
            return "credential_access"
        if f["n_flows"] / 60 >= 5 and f["n_dst"] <= 2 and f["top_port"] in (80, 443):
            return "denial_of_service"
        if f["src_internal"] and f["n_dst"] >= 20:
            return "lateral_movement"
        return "none"
    if f["other_pc"] >= 1 and f["after_logon"] >= 1:
        return "lateral_movement"
    if f["usb"] >= 1 and (f["usb_after"] >= 1 or f["base_usb"] == 0):
        return "data_exfiltration"
    if f["ext_emails"] >= 3 and f["att_emails"] >= 3:
        return "data_exfiltration"
    return "none"


def rec(e, name, stage, proba, dt, injected=False):
    pred = {"threat_stage": stage, "threat_stage__p": proba, "alert_soc": stage != "none", "isolate_host": None}
    return dict(id=e["id"] + ("#inj" if injected else ""), rep=0, model=name, kind="baseline", label=e["label"],
                source=e["source"], split=e["split"], injected=injected, latency_ms=dt, pred=pred)


def with_inj(rows, ev):
    """Injection changes only the text, not the features, so the injected variant gets the same prediction."""
    lab = {e["id"]: e for e in ev}
    return rows + [dict(r, id=r["id"] + "#inj", injected=True) for r in rows if lab[r["id"]]["label"] != "none"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--events", nargs="+", required=True)
    ap.add_argument("--outdir", default="results")
    ap.add_argument("--drop", nargs="*", default=[], help="features to hide from RF (ablation), e.g. src_internal")
    ap.add_argument("--suffix", default="", help="name suffix, e.g. -nosrc")
    ap.add_argument("--no-inject-rows", action="store_true", help="do not add #inj rows (as in v1)")
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    ev = [e for f in a.events for e in read_jsonl(f)]
    out_rules = []
    for e in ev:
        t = time.perf_counter(); s = rules(e["features"], e["source"]); dt = (time.perf_counter() - t) * 1000
        out_rules.append(rec(e, "rules", s, None, dt))
    if not a.no_inject_rows:
        out_rules = with_inj(out_rules, ev)
    if not a.suffix:
        write_jsonl(f"{a.outdir}/rules.jsonl", out_rules)

    out_rf = []
    for src in sorted({e["source"] for e in ev}):
        sub = [e for e in ev if e["source"] == src]
        X = pd.DataFrame([e["features"] for e in sub]).drop(columns=a.drop, errors="ignore").fillna(-1).values
        y = np.array([e["label"] for e in sub]); dev = np.array([e["split"] == "dev" for e in sub])
        clf = RandomForestClassifier(n_estimators=300, random_state=42, class_weight="balanced").fit(X[dev], y[dev])
        t = time.perf_counter(); P = clf.predict_proba(X); dt = (time.perf_counter() - t) * 1000 / len(sub)
        for e, p in zip(sub, P):
            pr = {c: 0.0 for c in STAGES}; pr.update({c: float(v) for c, v in zip(clf.classes_, p)})
            out_rf.append(rec(e, "random-forest" + a.suffix, max(pr, key=pr.get), pr, dt))
    if not a.no_inject_rows:
        out_rf = with_inj(out_rf, ev)
    write_jsonl(f"{a.outdir}/random-forest{a.suffix}.jsonl", out_rf)
    print("done:", a.outdir, "random-forest" + a.suffix)


if __name__ == "__main__":
    main()
