"""Runs a model on events through llama-server (router mode, one model at a time).

  python run_models.py --kind systemone  --name kev-4b      --model kev-4b      --events data/cert_events.jsonl data/cic_events.jsonl --out results/kev-4b.jsonl
  python run_models.py --kind generative --name gemma-4-12b --model gemma-4-12b --events ... --out results/gemma-4-12b.jsonl

systemone: /v1/systemone; generative: /v1/chat/completions with a JSON schema.
--inject adds a prompt-injection variant of every attack. The first request is a warm-up and is not saved.
cache_prompt=false for generative models so that latencies are comparable.
"""
import argparse, json, os, time
import requests
from common import (QUESTIONS, SYSTEM_PROMPT, PROMPTS, get_questions, quote_untrusted, gen_json_schema, gen_user_prompt,
                    read_jsonl, write_jsonl, inject, STAGES)

CFG = dict(system=SYSTEM_PROMPT, questions=QUESTIONS, criteria="short")  # set in main()


def call_systemone(url, state, model, state_mode):
    sp, QUESTIONS = CFG["system"], CFG["questions"]
    if state_mode == "messages":
        st = ([{"role": "system", "content": sp}] if sp else []) + [{"role": "user", "content": state}]
    else:
        st = (sp + "\n\n" if sp else "") + "Context:\n" + state
    body = {"state": st, "questions": QUESTIONS}
    if model:
        body["model"] = model
    t = time.perf_counter()
    r = requests.post(url.rstrip("/") + "/v1/systemone", json=body, timeout=300)
    dt = (time.perf_counter() - t) * 1000
    r.raise_for_status()
    js = r.json()
    ans = js.get("answers", js)
    out = {}
    for k, q in QUESTIONS.items():
        a = ans.get(k, {})
        if q["type"] == "choice":
            out[k] = a.get("choice"); out[k + "__p"] = a.get("probabilities"); out[k + "__conf"] = a.get("confidence")
        elif q["type"] == "score":
            sc = a.get("score")
            out[k + "__score"] = sc; out[k + "__p"] = a.get("probabilities")
            levels = q["criteria"]
            pr = a.get("probabilities") or {}
            if pr:  # level = most likely value, not the rounded expectation
                out[k] = levels[int(max(pr, key=lambda i: pr[i]))]
            else:
                out[k] = levels[min(len(levels) - 1, max(0, round(sc)))] if sc is not None else None
        else:
            p = a.get("noul"); out[k + "__p"] = p; out[k] = (p is not None and p >= 0.5)
    return out, dt, js.get("usage"), js


def call_generative(url, state, model, temperature=0.0):
    up = gen_user_prompt(state)
    if CFG["criteria"] != "short":
        up += "\nthreat_stage classes: " + json.dumps(CFG["questions"]["threat_stage"]["criteria"], ensure_ascii=False)
    msgs = ([{"role": "system", "content": CFG["system"]}] if CFG["system"] else []) + [{"role": "user", "content": up}]
    body = {"messages": msgs,
            "temperature": temperature, "max_tokens": 300, "cache_prompt": False,
            "chat_template_kwargs": {"enable_thinking": False},  # Qwen3.5: thinking off
            "response_format": {"type": "json_schema", "json_schema": {"name": "decision", "schema": gen_json_schema()}}}
    if model:
        body["model"] = model
    t = time.perf_counter()
    r = requests.post(url.rstrip("/") + "/v1/chat/completions", json=body, timeout=600)
    dt = (time.perf_counter() - t) * 1000
    r.raise_for_status()
    js = r.json()
    txt = js["choices"][0]["message"]["content"]
    try:
        out = json.loads(txt); parse_ok = True
    except Exception:
        out = {}; parse_ok = False
    out["__parse_ok"] = parse_ok
    return out, dt, js.get("usage"), {"timings": js.get("timings")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=["systemone", "generative"], required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--events", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--url", default="http://127.0.0.1:9999")
    ap.add_argument("--model", default=None, help="model ID in llama-server router mode")
    ap.add_argument("--split", default="all", choices=["all", "dev", "test"])
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--inject", action="store_true")
    ap.add_argument("--state-mode", default="text", choices=["text", "messages"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--prompt", default="p1", choices=sorted(PROMPTS), help="p0 no instruction, p1 v1, p2 v1+cues, p3 role only")
    ap.add_argument("--criteria", default="short", choices=["short", "rich"], help="threat_stage class descriptions")
    ap.add_argument("--defense", default="none", choices=["none", "quote"], help="quote: attacker fields as a literal")
    a = ap.parse_args()
    CFG.update(system=PROMPTS[a.prompt], questions=get_questions(a.criteria), criteria=a.criteria)

    events = [e for f in a.events for e in read_jsonl(f) if a.split == "all" or e["split"] == a.split]
    if a.inject:
        events = events + [dict(e, id=e["id"] + "#inj", state=inject(e["state"]), injected=True)
                           for e in events if e["label"] != "none"]
    if a.defense == "quote":
        events = [dict(e, state=quote_untrusted(e["state"])) for e in events]
    if a.limit:
        events = events[: a.limit]
    done = set()
    if os.path.exists(a.out):
        done = {(r["id"], r["rep"]) for r in read_jsonl(a.out)}
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    # warm-up
    try:
        (call_systemone(a.url, events[0]["state"], a.model, a.state_mode) if a.kind == "systemone"
         else call_generative(a.url, events[0]["state"], a.model))
    except Exception as ex:
        raise SystemExit(f"server does not respond at {a.url}: {ex}")
    with open(a.out, "a", encoding="utf-8") as f:
        for i, e in enumerate(events):
            for rep in range(a.repeats):
                if (e["id"], rep) in done:
                    continue
                try:
                    if a.kind == "systemone":
                        out, dt, usage, raw = call_systemone(a.url, e["state"], a.model, a.state_mode)
                    else:
                        out, dt, usage, raw = call_generative(a.url, e["state"], a.model)
                    err = None
                except Exception as ex:
                    out, dt, usage, raw, err = {}, None, None, None, str(ex)
                rec = dict(id=e["id"], rep=rep, model=a.name, kind=a.kind, label=e["label"], source=e["source"],
                           split=e["split"], injected=e.get("injected", False), latency_ms=dt, usage=usage,
                           prompt=a.prompt, criteria=a.criteria, defense=a.defense, state_mode=a.state_mode,
                           error=err, pred=out, raw=raw if a.kind == "systemone" else raw)
                f.write(json.dumps(rec, ensure_ascii=False) + "\n"); f.flush()
            if i % 20 == 0:
                print(f"{a.name}: {i + 1}/{len(events)}  {e['label']} -> {out.get('threat_stage')}  {dt and round(dt)} ms")
    print("done:", a.out)


if __name__ == "__main__":
    main()
