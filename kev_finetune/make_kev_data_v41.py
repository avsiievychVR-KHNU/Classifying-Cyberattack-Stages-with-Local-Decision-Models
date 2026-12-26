"""v4.1: data/*_events_v41.jsonl (+ CIC test from v2 without Source Host) -> data/kev41_{train,val,test}.jsonl.
Identical texts are kept once, priority test > val > train."""
import json, collections, sys, os
import pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "experiment"))
from common import STAGE_CRITERIA

rows = [json.loads(l) for f in ("data/cert_events_v41.jsonl", "data/cic_events_v41.jsonl") for l in open(f, encoding="utf-8")]
rows += [r for f in ("data/cic_events_v2.jsonl",) for r in map(json.loads, open(f, encoding="utf-8")) if r["split"] == "test"]
for r in rows:
    if r["source"] == "CIC-IDS2017":
        r["state"] = "\n".join(l for l in r["state"].split("\n") if not l.startswith("Source Host:")); r["features"].pop("src_internal", None)
assert len({r["id"] for r in rows}) == len(rows), "duplicate ids"
# CERT: no user in two parts
us = collections.defaultdict(set)
for r in rows:
    if r["source"] == "CERT-r4.2": us[r["user"]].add(r["split"])
assert all(len(v) == 1 for v in us.values()), "user in several parts"
# CIC: train windows (60 s) do not overlap val/test windows of the same attack type
cic = [r for r in rows if r["source"] == "CIC-IDS2017"]
for lab in {r["orig_label"] for r in cic} - {"BENIGN"}:
    t = {sp: [pd.Timestamp(r["window_start"]) for r in cic if r["orig_label"] == lab and r["split"] == sp] for sp in ("train", "val", "test")}
    if t["train"] and (t["val"] or t["test"]):
        assert max(t["train"]) + pd.Timedelta(minutes=1) <= min(t["val"] + t["test"]), lab
    if t["val"] and t["test"]:
        assert max(t["val"]) + pd.Timedelta(minutes=1) <= min(t["test"]), lab
# benign CIC: day-hour blocks are not shared
bl = collections.defaultdict(set)
for r in cic:
    if r["orig_label"] == "BENIGN":
        ts = pd.Timestamp(r["window_start"]); bl[(ts.date(), ts.hour)].add(r["split"])
assert all(len(v) == 1 for v in bl.values()), "hour block in several parts"
# identical text only once and in one part; label conflicts are printed
byt = collections.defaultdict(list)
for r in rows: byt[r["state"]].append(r)
print("identical texts with different labels:", sum(len({r["label"] for r in v}) > 1 for v in byt.values()))
drop = set()
for v in byt.values():
    v.sort(key=lambda r: ("test", "val", "train").index(r["split"]))
    drop |= {r["id"] for r in v[1:] if r["split"] != "test"}
print("copies removed:", collections.Counter((r["split"], r["source"][:4], r["label"]) for r in rows if r["id"] in drop))
rows = [r for r in rows if r["id"] not in drop]
with open("data/events_v41_all.jsonl", "w", encoding="utf-8") as f:  # same with features, for RF
    for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")

for sp in ("train", "val", "test"):
    with open(f"data/kev41_{sp}.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            if r["split"] != sp: continue
            q = {"threat_stage": {"type": "choice", "instructions": "Current inferred stage of the cyber attack lifecycle.",
                                  "criteria": STAGE_CRITERIA, "label": r["label"]},
                 "alert_soc": {"type": "noul", "instructions": "Whether an incident alert must be dispatched to security operators.",
                               "label": r["label"] != "none"}}
            f.write(json.dumps({"state": r["state"], "questions": q, "_meta": {"id": r["id"], "source": r["source"]}}, ensure_ascii=False) + "\n")
print(collections.Counter((r["split"], r["source"][:4], r["label"]) for r in rows))
print({sp: sum(r["split"] == sp for r in rows) for sp in ("train", "val", "test")})

