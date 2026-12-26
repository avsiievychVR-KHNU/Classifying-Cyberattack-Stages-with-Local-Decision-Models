"""Extra (descriptive, not for selection): Kev answers by group, p(lateral), seed agreement, WinRM/WMI separately."""
import json,os,collections as C
B=os.environ["LMDG_DIR"]; R=[json.loads(l) for l in open(B+r"\events\lmdg_events.jsonl",encoding="utf-8")]
for k in "BA":
    first={}
    for r in R: first.setdefault(r["state_"+k],r["id"])
    Q=[]
    for s in "123":
        P={}
        for l in open(f"{B}\\eval\\v41-s{s}-e2-{k}\\predictions.jsonl",encoding="utf-8"):
            x=json.loads(l); P[x["id"]]=x["prediction"]["probabilities"]
        g=lambda r:P[first[r["state_"+k]]]; top=lambda r:max(g(r)["threat_stage"],key=g(r)["threat_stage"].get); Q.append([top(r) for r in R])
        print(k,"seed",s)
        for n,f in {"source":lambda r:r["view"]=="source","target":lambda r:r["view"]=="target","benign":lambda r:r["label"]=="none","benign WinRM":lambda r:r["label"]=="none" and r["winrm_out"]>0}.items():
            z=[r for r in R if f(r)]; pl=sorted(g(r)["threat_stage"]["lateral_movement"] for r in z)
            print("  ",n,len(z),dict(C.Counter(map(top,z))),"p(lateral) median %.4f max %.4f"%(pl[len(pl)//2],pl[-1]),"alert_soc>0.5:",sum(g(r)["alert_soc"]["true"]>.5 for r in z))
        print("   false by host",C.Counter((r["host"],top(r)) for r in R if r["label"]=="none" and top(r)!="none").most_common(6))
    print("  all seeds agree:",sum(len(set(t))==1 for t in zip(*Q)),"/",len(R))
