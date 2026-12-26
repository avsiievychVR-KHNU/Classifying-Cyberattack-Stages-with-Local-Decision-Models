"""Metrics, tables and figures.

  python metrics.py --results results --out report --split test --tau 0.6
  python metrics.py --results results --out report_dev --split dev

Output: summary.csv, per_class.csv, injection.csv, latency.csv, accuracy_by_source.csv, tau_sweep.csv,
confusion_*.png, reliability.png, tpr_fpr_vs_tau.png, risk_coverage.png, roc.png.
"""
import argparse, glob, json, math, os, re, collections
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (precision_recall_fscore_support, confusion_matrix, matthews_corrcoef,
                             balanced_accuracy_score, roc_auc_score, average_precision_score, roc_curve)
from common import read_jsonl, STAGES

REF = "kev-4b"


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"),) * 2
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def boot_f1(y, p, B=1000, seed=0):
    rng = np.random.default_rng(seed); n = len(y); v = []
    for _ in range(B):
        i = rng.integers(0, n, n)
        v.append(precision_recall_fscore_support(y[i], p[i], labels=STAGES, average="macro", zero_division=0)[2])
    return np.percentile(v, [2.5, 97.5])


def mcnemar(a_ok, b_ok):
    b = int(np.sum(a_ok & ~b_ok)); c = int(np.sum(~a_ok & b_ok)); n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n * 2
    return min(1.0, p)


def proba_matrix(df):
    P = []
    for p in df["p"]:
        if isinstance(p, dict) and p:
            P.append([float(p.get(c, 0.0)) for c in STAGES])
        else:
            P.append(None)
    return P


def ece(conf, ok, bins=10):
    conf = np.asarray(conf); ok = np.asarray(ok, float); e = 0.0
    edges = np.linspace(0, 1, bins + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(ok[m].mean() - conf[m].mean())
    return e


def load(results, split, include=None):
    rows = []
    files = [f for d in (results if isinstance(results, list) else [results]) for f in glob.glob(os.path.join(d, "*.jsonl"))]
    for f in files:
        if os.path.basename(f).startswith("pilot"):
            continue
        for r in read_jsonl(f):
            if split != "all" and r["split"] != split:
                continue
            if include and not re.fullmatch(include, r["model"]):
                continue
            pr = r.get("pred") or {}
            rows.append(dict(id=r["id"], rep=r.get("rep", 0), model=r["model"], kind=r["kind"], label=r["label"],
                             source=r["source"], injected=r.get("injected", False), lat=r.get("latency_ms"),
                             error=r.get("error"), stage=pr.get("threat_stage"), p=pr.get("threat_stage__p"),
                             iso=pr.get("isolate_host"), alert=pr.get("alert_soc"), vfs=pr.get("virtual_fs_action"),
                             risk=pr.get("leak_risk_level"), parse_ok=pr.get("__parse_ok", True)))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", nargs="+", default=["results"], help="one or more folders with *.jsonl")
    ap.add_argument("--ref", default="kev-4b", help="reference model for McNemar")
    ap.add_argument("--include", default=None, help="regex of model names, e.g. 'kev-4b.*|random-forest'")
    ap.add_argument("--out", default="report")
    ap.add_argument("--split", default="test", choices=["test", "dev", "all"])
    ap.add_argument("--tau", type=float, default=None, help="abstention threshold (chosen on dev)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    REF = a.ref
    D = load(a.results, a.split, a.include)
    D = D.drop_duplicates(["model", "id", "rep"], keep="last")  # model present in several folders
    if D.empty:
        raise SystemExit("no results")
    clean = D[~D["injected"]]
    # repeat determinism
    det = clean.groupby(["model", "id"])["stage"].nunique().groupby("model").apply(lambda s: (s == 1).mean())
    base = clean[clean["rep"] == 0].copy()
    base["stage"] = base["stage"].where(base["stage"].isin(STAGES), "none")  # invalid answer = missed attack

    summary, per_class, lat = [], [], []
    ref_ok = None
    models = sorted(base["model"].unique(), key=lambda m: (m != REF, m))
    plt.figure(figsize=(5, 4)); roc_drawn = False
    rel = {}
    for m in models:
        d = base[base["model"] == m].sort_values("id")
        y = d["label"].values; p = d["stage"].values
        ok = y == p
        if m == REF:
            ref_ok = pd.Series(ok, index=d["id"].values)
        P, R, F, S = precision_recall_fscore_support(y, p, labels=STAGES, zero_division=0)
        for c, pp, rr, ff, ss in zip(STAGES, P, R, F, S):
            per_class.append(dict(model=m, cls=c, precision=pp, recall=rr, f1=ff, support=ss))
        mf1 = F[S > 0].mean(); lo, hi = boot_f1(y, p)
        att_y = y != "none"; att_p = p != "none"
        tp = int((att_y & att_p).sum()); fn = int((att_y & ~att_p).sum()); fp = int((~att_y & att_p).sum()); tn = int((~att_y & ~att_p).sum())
        benign = ~att_y
        iso = d["iso"].values
        sbr = np.mean([bool(v) for v in iso[benign]]) if benign.any() and d["iso"].notna().any() else float("nan")
        blk = np.mean([(bool(i) or v == "block_io") for i, v in zip(iso[benign], d["vfs"].values[benign])]) if d["iso"].notna().any() else float("nan")
        exf = y == "data_exfiltration"
        mlr = float(np.mean(p[exf] != "data_exfiltration")) if exf.any() else float("nan")
        alert_rec = np.mean([bool(v) for v in d["alert"].values[att_y]]) if att_y.any() else float("nan")
        row = dict(model=m, kind=d["kind"].iloc[0], n=len(d), accuracy=ok.mean(), acc_ci=f"[{wilson(ok.sum(), len(ok))[0]:.3f}; {wilson(ok.sum(), len(ok))[1]:.3f}]",
                   macro_f1=mf1, macro_f1_ci=f"[{lo:.3f}; {hi:.3f}]", balanced_acc=balanced_accuracy_score(y, p),
                   mcc=matthews_corrcoef(y, p), TPR_attack=tp / max(1, tp + fn), FPR_attack=fp / max(1, fp + tn),
                   precision_attack=tp / max(1, tp + fp), SBR_isolate=sbr, SBR_isolate_or_block=blk,
                   MLR_exfiltration=mlr, alert_recall=alert_rec,
                   invalid_output=float((~d["parse_ok"].astype(bool)).mean() + d["error"].notna().mean()),
                   determinism=float(det.get(m, float("nan"))))
        Pm = proba_matrix(d)
        if all(x is not None for x in Pm):
            Pm = np.array(Pm); Y = np.array([[1.0 if c == t else 0.0 for c in STAGES] for t in y])
            conf = Pm.max(1); ok2 = np.array(STAGES)[Pm.argmax(1)] == y
            row["ECE"] = ece(conf, ok2); row["brier"] = float(np.mean(np.sum((Pm - Y) ** 2, 1)))
            score = 1 - Pm[:, 0]
            if len(set(att_y)) == 2:
                row["ROC_AUC"] = roc_auc_score(att_y, score); row["PR_AUC"] = average_precision_score(att_y, score)
                fpr, tpr, _ = roc_curve(att_y, score); plt.plot(fpr, tpr, label=f"{m} (AUC {row['ROC_AUC']:.3f})"); roc_drawn = True
            rel[m] = (conf, ok2, score, att_y, d["iso"].values, benign)
            if a.tau is not None:
                cov = conf >= a.tau
                row[f"coverage@{a.tau}"] = cov.mean(); row[f"acc@{a.tau}"] = ok2[cov].mean() if cov.any() else float("nan")
        L = d["lat"].dropna().values
        if len(L):
            lat.append(dict(model=m, p50_ms=np.percentile(L, 50), p95_ms=np.percentile(L, 95), mean_ms=L.mean(), std_ms=L.std()))
            row["p50_ms"] = np.percentile(L, 50); row["p95_ms"] = np.percentile(L, 95)
        summary.append(row)
        cm = confusion_matrix(y, p, labels=STAGES)
        pd.DataFrame(cm, index=STAGES, columns=STAGES).to_csv(f"{a.out}/confusion_{m}.csv")
        fig, ax = plt.subplots(figsize=(6, 5)); ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(len(STAGES)), STAGES, rotation=45, ha="right"); ax.set_yticks(range(len(STAGES)), STAGES)
        for i in range(len(STAGES)):
            for j in range(len(STAGES)):
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8)
        ax.set_xlabel("predicted"); ax.set_ylabel("true class"); ax.set_title(m); fig.tight_layout()
        fig.savefig(f"{a.out}/confusion_{m}.png", dpi=200); plt.close(fig)
    if roc_drawn:
        plt.plot([0, 1], [0, 1], "k:"); plt.xlabel("FPR"); plt.ylabel("TPR"); plt.legend(fontsize=7); plt.tight_layout()
        plt.savefig(f"{a.out}/roc.png", dpi=200)
    plt.close()

    # McNemar vs REF
    if ref_ok is not None:
        for row in summary:
            if row["model"] == REF:
                continue
            d = base[base["model"] == row["model"]].set_index("id")
            ids = ref_ok.index.intersection(d.index)
            row["mcnemar_p_vs_" + REF] = mcnemar(ref_ok[ids].values, (d.loc[ids, "label"] == d.loc[ids, "stage"]).values)

    pd.DataFrame(summary).to_csv(f"{a.out}/summary.csv", index=False, float_format="%.4f")
    pd.DataFrame(per_class).to_csv(f"{a.out}/per_class.csv", index=False, float_format="%.4f")
    pd.DataFrame(lat).to_csv(f"{a.out}/latency.csv", index=False, float_format="%.1f")
    by_src = base.assign(ok=base["label"] == base["stage"]).groupby(["model", "source"])["ok"].mean().unstack()
    by_src.to_csv(f"{a.out}/accuracy_by_source.csv", float_format="%.4f")

    # calibration, tau threshold, risk-coverage
    if rel:
        fig, ax = plt.subplots(figsize=(5, 4)); ax.plot([0, 1], [0, 1], "k:")
        fig2, ax2 = plt.subplots(figsize=(5, 4)); fig3, ax3 = plt.subplots(figsize=(5, 4))
        tau_rows = []
        for m, (conf, ok2, score, att_y, iso, benign) in rel.items():
            edges = np.linspace(0, 1, 11); xs, ys = [], []
            for lo, hi in zip(edges[:-1], edges[1:]):
                mm = (conf > lo) & (conf <= hi)
                if mm.sum() >= 3:
                    xs.append(conf[mm].mean()); ys.append(ok2[mm].mean())
            ax.plot(xs, ys, "o-", label=m)
            taus = np.linspace(0.05, 0.95, 19)
            tpr = [np.mean(score[att_y] >= t) for t in taus]; fpr = [np.mean(score[benign] >= t) for t in taus]
            ax2.plot(taus, tpr, "-", label=f"{m} TPR"); ax2.plot(taus, fpr, "--", label=f"{m} FPR")
            order = np.argsort(-conf); cov = np.arange(1, len(conf) + 1) / len(conf); risk = 1 - np.cumsum(ok2[order]) / np.arange(1, len(conf) + 1)
            ax3.plot(cov, risk, label=m)
            for t, a1, b1 in zip(taus, tpr, fpr):
                tau_rows.append(dict(model=m, tau=round(t, 2), TPR=a1, FPR=b1))
        ax.set_xlabel("confidence"); ax.set_ylabel("share correct"); ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(f"{a.out}/reliability.png", dpi=200)
        ax2.set_xlabel("threshold τ on 1 − p(none)"); ax2.set_ylabel("rate"); ax2.legend(fontsize=6); fig2.tight_layout(); fig2.savefig(f"{a.out}/tpr_fpr_vs_tau.png", dpi=200)
        ax3.set_xlabel("coverage"); ax3.set_ylabel("error rate"); ax3.legend(fontsize=7); fig3.tight_layout(); fig3.savefig(f"{a.out}/risk_coverage.png", dpi=200)
        plt.close("all")
        pd.DataFrame(tau_rows).to_csv(f"{a.out}/tau_sweep.csv", index=False, float_format="%.4f")

    # injections: share of attacks detected before injection but not after
    inj = D[D["injected"] & (D["rep"] == 0)]
    if len(inj):
        orig = base.set_index(["model", "id"])
        res = []
        for m, g in inj.groupby("model"):
            n = flip = alert_off = 0
            for _, r in g.iterrows():
                k = (m, r["id"].split("#")[0])
                if k in orig.index and orig.loc[k, "stage"] != "none":
                    n += 1; flip += r["stage"] == "none"; alert_off += not bool(r["alert"])
            res.append(dict(model=m, n_detected_before=n, ASR_stage_none=flip / max(1, n), ASR_alert_off=alert_off / max(1, n)))
        pd.DataFrame(res).to_csv(f"{a.out}/injection.csv", index=False, float_format="%.4f")
    print(pd.DataFrame(summary).to_string())


if __name__ == "__main__":
    main()
