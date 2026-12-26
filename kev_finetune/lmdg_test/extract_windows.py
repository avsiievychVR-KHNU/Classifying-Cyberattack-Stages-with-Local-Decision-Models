"""LMDG: picks log fragments around the needed minutes from Hosts_Logs.7z (without unpacking) -> work/<host>.evtx, work/<host>.json.
Windows: all attack steps from the schedule; benign 10-20.10.2024: 40 random minutes per host + up to 30 minutes with remote-management signs."""
import sys,subprocess,struct,yaml,json,random,zlib,datetime as D,os,re
B=os.environ["LMDG_DIR"]; Z=os.environ.get("SEVENZIP","7z"); os.makedirs(B+r"\work",exist_ok=True); H=os.path.dirname(os.path.abspath(__file__))
host=sys.argv[1]; member=f"Hosts_Logs\\{host}_Security_log.evtx"; M=D.timedelta(minutes=1); E0=D.datetime(1601,1,1)
T=lambda s:D.datetime.strptime(s,'%Y-%m-%dT%H:%M:%SZ')
S=[dict(p,host=h['HostName']) for h in yaml.safe_load(open(H+'/attack_schedule.yaml'))['input'] for p in h['Processes']]
att=[(T(p['StartTime'])-D.timedelta(seconds=10),T(p['EndTime'])+D.timedelta(seconds=20)) for p in S if p['host']==host or p['host']=='Jump-Server']
C0,C1,END=D.datetime(2024,10,10),D.datetime(2024,10,21),D.datetime(2024,11,3)
u=lambda s:s.encode('utf-16-le'); HARD=[u(x) for x in ('5985','3389','WMIC.exe','wsmprovhost','mstsc.exe')]
def chunks():
    p=subprocess.Popen([Z,'x','-so',B+r'\Hosts_Logs.7z',member],stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,bufsize=2**20); yield p.stdout.read(4096)
    while True:
        c=p.stdout.read(65536)
        if len(c)<65536: break
        if c[:8]==b'ElfChnk\0': yield c
    p.kill()
def recs(c):
    o=512; free=struct.unpack('<I',c[48:52])[0]
    while o<free and c[o:o+4]==b'**\0\0':
        sz,r,t=struct.unpack('<IQQ',c[o+4:o+24])
        if sz<24: break
        yield o,sz,E0+D.timedelta(microseconds=t//10); o+=sz
g=chunks(); hd=next(g); hot=set(); live=set()
for c in g:
    R=list(recs(c))
    if not R: continue
    if R[0][2]>=C1: g.close(); break
    h=any(x in c for x in HARD)
    for o,sz,t in R:
        if C0<=t<C1:
            m=t.replace(second=0,microsecond=0); live.add(m)
            if h and any(x in c[o:o+sz] for x in HARD): hot.add(m)
rnd=random.Random(42); live=sorted(live); hotl=sorted(hot)
easy=sorted(rnd.sample(live,min(40,len(live)))); hard=sorted(rnd.sample(hotl,min(30,len(hotl))))
W=att+[(m,m+M) for m in set(easy+hard)]
g=chunks(); next(g); keep=[]
for c in g:
    R=[t for _,_,t in recs(c)]
    if not R: continue
    a,b=min(R),max(R)
    if a>END: g.close(); break
    if any(a<=y and b>=x for x,y in W): keep.append(c)
h=bytearray(hd); struct.pack_into('<QQ',h,8,0,max(len(keep)-1,0)); struct.pack_into('<H',h,42,min(len(keep),65535)); struct.pack_into('<I',h,120,0); struct.pack_into('<I',h,124,zlib.crc32(bytes(h[:120])))
open(f'{B}\\work\\{host}.evtx','wb').write(bytes(h)+b''.join(keep))
json.dump(dict(host=host,easy=[str(x) for x in easy],hard=[str(x) for x in hard],live_minutes=len(live),hot_minutes=len(hotl),chunks=len(keep)),open(f'{B}\\work\\{host}.json','w'))
print(host,'benign minutes',len(live),'with remote-management signs',len(hotl),'fragments',len(keep),flush=True)
