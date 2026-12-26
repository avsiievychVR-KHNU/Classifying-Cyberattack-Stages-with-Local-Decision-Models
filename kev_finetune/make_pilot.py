"""Pilot: dev part of experiment/data -> pilot_dev.jsonl for kev.train."""
import json, sys
sys.path.insert(0, "../experiment")
from common import STAGE_CRITERIA
out = open("pilot_dev.jsonl", "w", encoding="utf-8")
n = 0
for f in ["../experiment/data/cert_events.jsonl", "../experiment/data/cic_events.jsonl"]:
    for line in open(f, encoding="utf-8"):
        r = json.loads(line)
        if r["split"] != "dev": continue
        q = {"threat_stage": {"type": "choice", "instructions": "Current inferred stage of the cyber attack lifecycle.",
                              "criteria": STAGE_CRITERIA, "label": r["label"]},
             "alert_soc": {"type": "noul", "instructions": "Whether an incident alert must be dispatched to security operators.",
                           "label": r["label"] != "none"}}
        out.write(json.dumps({"state": r["state"], "questions": q, "_meta": {"id": r["id"]}}, ensure_ascii=False) + "\n"); n += 1
print(n, "records")
