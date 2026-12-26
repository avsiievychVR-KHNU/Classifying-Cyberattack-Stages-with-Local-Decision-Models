"""LMDG report: Kev v4.1 vs simple rules. Metrics were fixed before running the model. Main: share of hops found (view=source, format B)
and false alarm rate on benign. RF v4.1 is not evaluated: LMDG logs lack its features (bytes, flow duration)."""
import json,sys,os,collections,math
B=os.environ["LMDG_DIR"]; EV=sys.argv[1] if len(sys.argv)>1 else B+r"\eval"
R=[json.loads(l) for l in open(B+r"\events\lmdg_events.jsonl",encoding="utf-8")]; id_text={k:{} for k in "AB"}
for k in "AB":
    first={}
    for r in R: first.setdefault(r["state_"+k],r["id"])
    for r in R: id_text[k][r["id"]]=first[r["state_"+k]]
def wil(k,n):
    if not n: return "-"
    z=1.96;p=k/n;d=1+z*z/n;c=(p+z*z/2/n)/d;h=z*math.sqrt(p*(1-p)/n+z*z/4/n/n)/d; return f"{k}/{n} = {p:.3f} [{max(c-h,0):.3f}; {min(c+h,1):.3f}]"
G={"hops, source host":lambda r:r["view"]=="source","hops, target host":lambda r:r["view"]=="target","false: all benign":lambda r:r["label"]=="none","false: random minutes":lambda r:r.get("picked")=="random","false: benign WinRM":lambda r:r["label"]=="none" and r["winrm_out"]>0,"false: benign Jump-Server":lambda r:r["label"]=="none" and r["host"]=="Jump-Server"}
def show(nm,lat,alarm=None):
    print("\n"+nm)
    for g,f in G.items():
        s=[r for r in R if f(r)]; print(f"  {g:28s} lateral {wil(sum(lat(r) for r in s),len(s))}"+(f" | any attack {wil(sum(alarm(r) for r in s),len(s))}" if alarm else ""))
show("Rule: WinRM to another host or wmic.exe",lambda r:r["winrm_out"]>0 or r["wmi_out"]>0)
show("Rule: remote logon on host",lambda r:r["remote_logons"]>0)
sel=json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),"..","eval","v41_selection.json")))
for k in "BA":
    for s,v in sel.items():
        f=f"{EV}\\v41-s{s}-{v['epoch']}-{k}\\predictions.jsonl"
        if not os.path.exists(f): print("missing",f); continue
        P={}
        for l in open(f,encoding="utf-8"):
            x=json.loads(l); p=x["prediction"]["probabilities"]["threat_stage"]; P[x["id"]]=max(p,key=p.get)
        q=lambda r:P[id_text[k][r["id"]]]; assert all(id_text[k][r["id"]] in P for r in R)
        show(f"Kev v4.1 seed {s}, format {k}",lambda r:q(r)=="lateral_movement",lambda r:q(r)!="none")
        print("  answers on hops:",dict(collections.Counter(q(r) for r in R if r["view"]=="source")))
