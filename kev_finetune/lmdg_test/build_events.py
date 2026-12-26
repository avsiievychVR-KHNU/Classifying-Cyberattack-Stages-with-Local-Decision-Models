"""work/*.jsonl -> LMDG events in two formats for Kev.
A (net)  - CIC v4.1 format lines without bytes and duration (event 5156 does not have them).
B (host) - the same + remote logons and new process names. No IPs, names, accounts or command lines.
Hop (lateral_movement): 60 s window around the main connection group of a step on Jump-Server; view=target is the same event in the target log.
Benign: 10-20.10.2024 only. Attack agent records (splunkd*) and traffic to the Caldera server are removed everywhere."""
import json,yaml,glob,os,re,random,collections,sys,datetime as D
H=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,H+'/../../experiment'); from common import STAGE_CRITERIA
W=os.environ["LMDG_DIR"]+r'\work'; OUT=os.environ["LMDG_DIR"]+r'\events'; os.makedirs(OUT,exist_ok=True)
T=D.datetime.fromisoformat; s_=D.timedelta
E={os.path.basename(f)[:-6]:[json.loads(l) for l in open(f,encoding='utf-8-sig') if l.strip()] for f in glob.glob(W+r'\*.jsonl')}; E={h:e for h,e in E.items() if e}
for e in E.values():
    for x in e: x['T']=T(x['t'])
IP={h:collections.Counter(x['SourceAddress'] for x in e if x['id']==5156 and x['Direction']=='%%14593' and x['SourceAddress'].startswith('192.168')).most_common(1)[0][0] for h,e in E.items()}; HOST={v:k for k,v in IP.items()}
base=lambda p:(p or '').replace('/','\\').split('\\')[-1].lower()
AG=re.compile(r'splunkd|caldera',re.I)
C2=collections.Counter((x['DestAddress'],x['DestPort']) for e in E.values() for x in e if x['id']==5156 and x['Direction']=='%%14593' and AG.search(x.get('Application') or '')); print('agent destinations:',C2.most_common(5))
c2ip={a for (a,p),n in C2.items() if a not in HOST and n>=20}; print('C2:',c2ip)
SV={21:"FTP",22:"SSH",80:"HTTP",443:"HTTPS",53:"DNS",139:"NetBIOS",445:"SMB",3389:"RDP",88:"Kerberos",389:"LDAP",123:"NTP",25:"SMTP",8080:"HTTP-alt",137:"NetBIOS-NS"}
SB={**SV,5985:"WinRM",5986:"WinRM",135:"RPC"}
internal=lambda a:a.startswith('192.168.') or a.startswith('10.')
def ev(h,a):
    w=[x for x in E[h] if a<=x['T']<a+s_(seconds=60)]
    fl=[x for x in w if x['id']==5156 and x['Direction']=='%%14593' and ':' not in x['DestAddress'] and not x['DestAddress'].startswith(('127.','224.','239.','255.')) and x['DestAddress']!=IP[h] and not x['DestAddress'].endswith('.255') and x['DestAddress'] not in c2ip and not AG.search(x.get('Application') or '')]
    lo=[x for x in w if x['id'] in(4624,4625) and x.get('LogonType') in('3','8','9','10') and re.match(r'\d',x.get('IpAddress') or '') and x['IpAddress'] not in(IP[h],'127.0.0.1')]
    pr=[base(x.get('NewProcessName')) for x in w if x['id']==4688 and not AG.search((x.get('NewProcessName') or ''))]
    return fl,lo,pr
def text(fl,lo,pr,kind):
    n=len(fl); P=collections.Counter(int(x['DestPort']) for x in fl); ds={x['DestAddress'] for x in fl}; S=SV if kind=='A' else SB
    pm=collections.Counter({'6':'TCP','17':'UDP'}.get(x['Protocol'],x['Protocol']) for x in fl)
    L=[f"Flows: {n}; flows/s: {n/60:.1f}",f"Distinct destination hosts: {len(ds)} (internal: {sum(map(internal,ds))}); distinct destination ports: {len(P)}",
       "Top destination ports: "+(", ".join(f"{p}/{S.get(p,'port')}({c})" for p,c in P.most_common(5)) or '-'),
       "Protocols: "+(", ".join(f"{k} {v/n:.0%}" for k,v in pm.most_common()) or '-')]
    if kind=='A': return "\n".join(["Event: aggregated network flows from one source over 60 s"]+L)
    ok=[x for x in lo if x['id']==4624]; hs=len({x['IpAddress'] for x in lo}); pk=", ".join(f"{k}({v})" for k,v in collections.Counter(x.get('AuthenticationPackageName') for x in lo).most_common())
    ap=collections.Counter((base(x['Application']),int(x['DestPort'])) for x in fl)
    return "\n".join(["Event: activity of one Windows host over 60 s"]+L+["Programs opening connections: "+(", ".join(f"{a} -> {p}/{S.get(p,'port')}({c})" for (a,p),c in ap.most_common(6)) or '-'),
       f"Remote logons to this host: {len(ok)} successful, {len(lo)-len(ok)} failed; from {hs} other hosts; authentication: {pk or '-'}",
       "New processes: "+(", ".join(f"{k}({v})" for k,v in collections.Counter(pr).most_common(8)) or '-')])
rnd=random.Random(42); R=[]
def add(h,a,label,view,**m):
    fl,lo,pr=ev(h,a)
    if view=='source' and not fl or (not fl and not lo): return False
    P=collections.Counter(int(x['DestPort']) for x in fl); adm=lambda q:sum(x['DestPort'] in q and x['DestAddress'] in HOST for x in fl)
    R.append(dict(id=f"lmdg-{view}-{h}-{a:%m%dT%H%M%S}",source='LMDG',label=label,view=view,host=h,start=str(a),state_A=text(fl,lo,pr,'A'),state_B=text(fl,lo,pr,'B'),n_flows=len(fl),winrm_out=adm({'5985','5986'}),
       ps_out=sum(base(x['Application']) in('powershell.exe','wmic.exe') and x['DestAddress'] in HOST for x in fl),wmi_out=sum(p in pr for p in('wmic.exe',)),remote_logons=len(lo),**m)); return True
S=[dict(p,host=h['HostName']) for h in yaml.safe_load(open(H+'/attack_schedule.yaml'))['input'] for p in h['Processes']]
for s in sorted([s for s in S if s['host']=='Jump-Server'],key=lambda s:s['StartTime']):
    a,b=T(s['StartTime'][:19]),T(s['EndTime'][:19])
    c=[x for x in E['Jump-Server'] if a<=x['T']<=b+s_(seconds=3) and x['id']==5156 and x['DestAddress'] in HOST and x['DestAddress']!=IP['Jump-Server'] and (x['DestPort']=='5985' or x['DestPort']=='135' and base(x['Application'])=='svchost.exe')]
    k=f"{s['Scenario']}.{s['Version']}.{s['Trial']}.{s['Step']}"
    if not c: print('NO hop',k); continue
    c0=max(c,key=lambda y:sum(y['T']<=z['T']<y['T']+s_(seconds=30) for z in c)); st=c0['T']-s_(seconds=rnd.randint(5,25)); tg=HOST[c0['DestAddress']]; m=dict(chain=k,target=tg,method='WinRM' if c0['DestPort']=='5985' else 'WMI')
    if not add('Jump-Server',st,'lateral_movement','source',**m): print('empty',k)
    if not add(tg,st,'lateral_movement','target',**m): print('empty target',k,tg)
for h in E:
    j=json.load(open(f'{W}\\{h}.json'))
    for x in sorted(set(j['easy']+j['hard'])): add(h,T(x),'none','normal',chain=None,target=None,method=None,picked='hard' if x in j['hard'] else 'random')
    
assert len({r['id'] for r in R})==len(R)
for k in 'AB':
    by=collections.defaultdict(set); 
    for r in R: by[r['state_'+k]].add(r['label'])
    print(k,'unique texts',len(by),'of',len(R),'; same text with different labels:',sum(len(v)>1 for v in by.values()))
    leak=re.compile(r'splunkd|caldera|192\.168|mimikatz|rubeus|lmt|administrator',re.I); print('  hints in text:',sum(bool(leak.search(r['state_'+k])) for r in R),collections.Counter(m.lower() for r in R for m in leak.findall(r['state_'+k])))
with open(OUT+r'\lmdg_events.jsonl','w',encoding='utf-8') as f:
    for r in R: f.write(json.dumps(r,ensure_ascii=False)+'\n')
for k in 'AB':
    with open(OUT+rf'\kev_lmdg_{k}.jsonl','w',encoding='utf-8') as f:
        seen=set()
        for r in R:
            if r['state_'+k] in seen: continue
            seen.add(r['state_'+k]); f.write(json.dumps({"state":r['state_'+k],"questions":{"threat_stage":{"type":"choice","instructions":"Current inferred stage of the cyber attack lifecycle.","criteria":STAGE_CRITERIA,"label":r['label']},"alert_soc":{"type":"noul","instructions":"Whether an incident alert must be dispatched to security operators.","label":r['label']!='none'}},"_meta":{"id":r['id'],"source":"LMDG"}},ensure_ascii=False)+'\n')
print(collections.Counter((r['view'],r['label'],r.get('picked')) for r in R),collections.Counter(r['method'] for r in R if r['view']=='source'))
N=[r for r in R if r['label']=='none']; P=[r for r in R if r['view']=='source']; Q=[r for r in R if r['view']=='target']
for nm,f in (('WinRM to another host',lambda r:r['winrm_out']>0),('WinRM or wmic.exe',lambda r:r['winrm_out']>0 or r['wmi_out']>0),('powershell/wmic -> another host',lambda r:r['ps_out']>0)):
    print('rule',nm,': hops',sum(map(f,P)),'/',len(P),'; false',sum(map(f,N)),'/',len(N),collections.Counter(r['host'] for r in N if f(r)).most_common(3))
print('rule remote logon on target:',sum(r['remote_logons']>0 for r in Q),'/',len(Q),'; false',sum(r['remote_logons']>0 for r in N),'/',len(N))
for r in (P[0],[p for p in P if p['method']=='WMI'][0],Q[0],[r for r in N if r['winrm_out']][0],[r for r in N if r['host']=='Jump-Server'][3]): print('-----',r['id'],r['label']); print(r['state_B'])
