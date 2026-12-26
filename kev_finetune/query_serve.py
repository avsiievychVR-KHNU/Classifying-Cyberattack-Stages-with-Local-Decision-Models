"""Runs kev_*.jsonl through a running kev.serve.

  python query_serve.py <data.jsonl> <out/predictions.jsonl> [url]"""
import json, math, sys, os, requests
src, out, url = sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "http://127.0.0.1:8008"
os.makedirs(os.path.dirname(out), exist_ok=True)
with open(out, "w", encoding="utf-8") as f:
    for l in open(src, encoding="utf-8"):
        r = json.loads(l)
        qs = {k: {kk: vv for kk, vv in q.items() if kk in ("type", "instructions", "criteria")} for k, q in r["questions"].items()}
        resp = requests.post(url + "/v1/systemone", json={"state": r["state"], "questions": qs}, timeout=300).json()
        lg = {"threat_stage": {k: math.log(max(v, 1e-12)) for k, v in resp["answers"]["threat_stage"]["probabilities"].items()},
              "alert_soc": {"true": math.log(max(resp["answers"]["alert_soc"]["noul"], 1e-12)), "false": math.log(max(1 - resp["answers"]["alert_soc"]["noul"], 1e-12))}}
        f.write(json.dumps({"id": r["_meta"]["id"], "prediction": {"logits": lg}}) + "\n")
print("ok", out)
