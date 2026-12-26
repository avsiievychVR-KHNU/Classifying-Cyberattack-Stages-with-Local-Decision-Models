"""train/calib from data/*_events_v3.jsonl and test from data/*_events_v2.jsonl -> data/kev3_{train,calib,test}.jsonl.
Checks that the parts do not overlap and that kev3_test equals kev_test."""
import json, collections, sys, os
import pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "experiment"))
from common import STAGE_CRITERIA

rows = [json.loads(l) for f in ("data/cert_events_v3.jsonl", "data/cic_events_v3.jsonl") for l in open(f, encoding="utf-8")]
assert all(r["split"] in ("train", "calib") for r in rows)
rows += [r for f in ("data/cert_events_v2.jsonl", "data/cic_events_v2.jsonl") for r in map(json.loads, open(f, encoding="utf-8")) if r["split"] == "test"]
assert len({r["id"] for r in rows}) == len(rows), "duplicate ids"
# CERT: no user in two parts
us = collections.defaultdict(set)
for r in rows:
    if r["source"] == "CERT-r4.2": us[r["user"]].add(r["split"])
assert all(len(v) == 1 for v in us.values()), "user in several parts"
# CIC: train windows (60 s) do not overlap calib/test windows of the same attack type
cic = [r for r in rows if r["source"] == "CIC-IDS2017"]
for lab in {r["orig_label"] for r in cic} - {"BENIGN"}:
    t = {sp: [pd.Timestamp(r["window_start"]) for r in cic if r["orig_label"] == lab and r["split"] == sp] for sp in ("train", "calib", "test")}
    if t["train"] and (t["calib"] or t["test"]):
        assert max(t["train"]) + pd.Timedelta(minutes=1) <= min(t["calib"] + t["test"]), lab
    if t["calib"] and t["test"]:
        assert max(t["calib"]) + pd.Timedelta(minutes=1) <= min(t["test"]), lab
# benign CIC: day-hour blocks are not shared
bl = collections.defaultdict(set)
for r in cic:
    if r["orig_label"] == "BENIGN":
        ts = pd.Timestamp(r["window_start"]); bl[(ts.date(), ts.hour)].add(r["split"])
assert all(len(v) == 1 for v in bl.values()), "hour block in several parts"
# CIC: identical texts in different parts (exact duplicates)
txt = collections.defaultdict(set)
for r in rows: txt[r["state"]].add(r["split"])
print("texts found in several parts:", sum(len(v) > 1 for v in txt.values()), "with test:", sum("test" in v and len(v) > 1 for v in txt.values()))

for sp in ("train", "calib", "test"):
    with open(f"data/kev3_{sp}.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            if r["split"] != sp: continue
            q = {"threat_stage": {"type": "choice", "instructions": "Current inferred stage of the cyber attack lifecycle.",
                                  "criteria": STAGE_CRITERIA, "label": r["label"]},
                 "alert_soc": {"type": "noul", "instructions": "Whether an incident alert must be dispatched to security operators.",
                               "label": r["label"] != "none"}}
            f.write(json.dumps({"state": r["state"], "questions": q, "_meta": {"id": r["id"], "source": r["source"]}}, ensure_ascii=False) + "\n")
print(collections.Counter((r["split"], r["source"][:4], r["label"]) for r in rows))
print({sp: sum(r["split"] == sp for r in rows) for sp in ("train", "calib", "test")})

a = [json.loads(l)["_meta"]["id"] for l in open("data/kev3_test.jsonl", encoding="utf-8")]
b = [json.loads(l)["_meta"]["id"] for l in open("data/kev_test.jsonl", encoding="utf-8")]
assert sorted(a) == sorted(b), "test v3 != test v2"; print("test v3 == test v2:", len(a))
