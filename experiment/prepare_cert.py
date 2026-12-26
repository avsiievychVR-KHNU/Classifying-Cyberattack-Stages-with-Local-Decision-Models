"""CERT Insider Threat r4.2 -> text user-day events.

Data: https://kilthub.cmu.edu/articles/dataset/Insider_Threat_Test_Dataset/12841247 (r4.2.tar.bz2, answers.tar.bz2).
Needs logon.csv, device.csv, file.csv, email.csv, LDAP/*.csv, answers/insiders.csv, answers/r4.2-*/.
--with-http adds rare domains from http.csv (~14 GB, slow).

Labels: scenarios 1-2 -> data_exfiltration; scenario 3 -> credential_access (keylogger day, only with --with-http)
or lateral_movement; other days -> none (half of the benign days are "hard": USB or off-hours work).

  python prepare_cert.py --root <cert>/r4.2 --answers <cert>/answers --out data/cert_events.jsonl --benign 200
"""
import argparse, glob, os, random, re, collections
import pandas as pd
from common import write_jsonl

DATE_RE = re.compile(r"(\d{2}/\d{2}/\d{4} \d{2}:\d{2}:\d{2})")
WORK_START, WORK_END = 7, 19
DOMAIN = "dtaa.com"


def read_answers(ans_dir, dataset="4.2"):
    ins = pd.read_csv(os.path.join(ans_dir, "insiders.csv"))
    ins = ins[ins["dataset"].astype(str) == dataset]
    days = {}  # (user, date) -> (scenario, set(types), has_keylogger)
    for _, r in ins.iterrows():
        path = os.path.join(ans_dir, f"r{dataset}-{int(r['scenario'])}", str(r["details"]))
        if not os.path.exists(path):
            cands = glob.glob(os.path.join(ans_dir, f"r{dataset}-{int(r['scenario'])}", f"*{r['user']}*"))
            if not cands:
                print("no answers file:", path); continue
            path = cands[0]
        with open(path, encoding="latin1") as f:
            for line in f:
                m = DATE_RE.search(line)
                if not m:
                    continue
                d = pd.to_datetime(m.group(1), format="%m/%d/%Y %H:%M:%S").date()
                key = (r["user"], d)
                sc, types, kl = days.get(key, (int(r["scenario"]), set(), False))
                types.add(line.split(",", 1)[0].strip())
                kl = kl or ("keylog" in line.lower())
                days[key] = (sc, types, kl)
    return ins, days


def ans_days_keys(ans_days):
    return [(k, None, None) for k in ans_days]


def stage_of(sc, types, kl, with_http):
    if sc in (1, 2):
        return "data_exfiltration"
    if sc == 3:
        if kl:
            return "credential_access" if with_http else None
        return "lateral_movement" if (types - {"http"}) else None
    return None


def load_csv(path, usecols=None, chunks=False):
    kw = dict(usecols=usecols, encoding="latin1")
    if chunks:
        return pd.read_csv(path, chunksize=500_000, **kw)
    df = pd.read_csv(path, **kw)
    df["date"] = pd.to_datetime(df["date"], format="%m/%d/%Y %H:%M:%S")
    df["day"] = df["date"].dt.date
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--answers", required=True)
    ap.add_argument("--out", default="data/cert_events.jsonl")
    ap.add_argument("--benign", type=int, default=200, help="number of benign days (half of them hard)")
    ap.add_argument("--max-per-class", type=int, default=150, help="max attack days per class (even across insiders)")
    ap.add_argument("--with-http", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    rnd = random.Random(a.seed)
    R = a.root

    ins, ans_days = read_answers(a.answers)
    insiders = set(ins["user"])
    print("days with attack labels:", len(ans_days))

    ldap = sorted(glob.glob(os.path.join(R, "LDAP", "*.csv")))
    roles = {}
    for lf in ldap:  # union of all months: users who left disappear from later files
        for r in pd.read_csv(lf).itertuples():
            roles[r.user_id] = {"role": r.role, "department": r.department}

    logon = load_csv(os.path.join(R, "logon.csv"))
    device = load_csv(os.path.join(R, "device.csv"))
    logon["after"] = ~logon["date"].dt.hour.between(WORK_START, WORK_END - 1)
    device["after"] = ~device["date"].dt.hour.between(WORK_START, WORK_END - 1)
    lg = logon[logon["activity"] == "Logon"]
    primary_pc = lg.groupby("user")["pc"].agg(lambda s: s.value_counts().index[0]).to_dict()
    pc_owner = {pc: u for u, pc in primary_pc.items()}

    # daily table for the user baseline (previous 60 days)
    daily = lg.groupby(["user", "day"]).agg(n_logon=("id", "size"), after=("after", "sum")).reset_index()
    usb = device[device["activity"] == "Connect"].groupby(["user", "day"]).size().rename("usb").reset_index()
    daily = daily.merge(usb, how="outer", on=["user", "day"]).fillna(0).sort_values(["user", "day"])
    daily["usb_day"] = (daily["usb"] > 0).astype(float)
    daily["after_day"] = (daily["after"] > 0).astype(float)
    for c in ["usb_day", "after_day", "n_logon"]:
        daily["base_" + c] = daily.groupby("user")[c].transform(lambda s: s.shift(1).rolling(60, min_periods=5).mean())
    base = daily.set_index(["user", "day"])

    attack_keys = []
    for (u, d), (sc, types, kl) in ans_days.items():
        st = stage_of(sc, types, kl, a.with_http)
        if st:
            attack_keys.append(((u, d), st, sc))
    # cap evenly across insiders so that one user does not dominate a class
    capped = []
    for st in sorted({s for _, s, _ in attack_keys}):
        per_user = collections.defaultdict(list)
        for k in attack_keys:
            if k[1] == st:
                per_user[k[0][0]].append(k)
        for v in per_user.values():
            rnd.shuffle(v)
        users_ = sorted(per_user); rnd.shuffle(users_); take = []
        while len(take) < a.max_per_class and any(per_user.values()):
            for u in users_:
                if per_user[u] and len(take) < a.max_per_class:
                    take.append(per_user[u].pop())
        capped += take
    attack_keys = capped
    attack_set = {k for k, _, _ in ans_days_keys(ans_days)}
    cand = daily[["user", "day", "usb", "after"]]
    cand = [(r.user, r.day, r.usb > 0 or r.after > 0) for r in cand.itertuples() if (r.user, r.day) not in attack_set]
    hard = [c for c in cand if c[2]]
    easy = [c for c in cand if not c[2]]
    rnd.shuffle(hard); rnd.shuffle(easy)
    nb = a.benign // 2
    benign_keys = [((u, d), "none", 0) for u, d, _ in hard[:nb] + easy[:a.benign - nb]]
    keys = attack_keys + benign_keys
    want = {k for k, _, _ in keys}
    users = {u for u, _ in want}
    print("attacks:", collections.Counter(s for _, s, _ in attack_keys), "benign:", len(benign_keys))

    def filt(df):
        return df[[(u, d) in want for u, d in zip(df["user"], df["day"])]]

    lg_w, dv_w = filt(logon), filt(device)
    fl_w = filt(load_csv(os.path.join(R, "file.csv"), usecols=["id", "date", "user", "pc", "filename"]))
    parts = []
    for ch in load_csv(os.path.join(R, "email.csv"), usecols=["date", "user", "pc", "to", "cc", "bcc", "size", "attachments"], chunks=True):
        ch = ch[ch["user"].isin(users)].copy()
        ch["date"] = pd.to_datetime(ch["date"], format="%m/%d/%Y %H:%M:%S"); ch["day"] = ch["date"].dt.date
        parts.append(filt(ch))
    em_w = pd.concat(parts) if parts else pd.DataFrame(columns=["user", "day"])
    ht_w = None
    if a.with_http:
        dom_users = collections.defaultdict(set); parts = []
        for ch in load_csv(os.path.join(R, "http.csv"), usecols=["date", "user", "url"], chunks=True):
            ch["dom"] = ch["url"].str.extract(r"https?://([^/]+)")[0]
            for dmn, u in zip(ch["dom"], ch["user"]):
                if len(dom_users[dmn]) < 60:
                    dom_users[dmn].add(u)
            ch = ch[ch["user"].isin(users)].copy()
            ch["date"] = pd.to_datetime(ch["date"], format="%m/%d/%Y %H:%M:%S"); ch["day"] = ch["date"].dt.date
            parts.append(filt(ch))
        ht_w = pd.concat(parts)
        rare = {d for d, us in dom_users.items() if len(us) < 50}
        ht_w["rare"] = ht_w["dom"].isin(rare)

    G = lambda df: {k: g for k, g in df.groupby(["user", "day"])} if len(df) else {}
    LG, DV, FL, EM = G(lg_w), G(dv_w), G(fl_w), G(em_w)
    HT = G(ht_w) if ht_w is not None else {}
    empty = pd.DataFrame()
    rows = []
    for (u, d), stage, sc in keys:
        l = LG.get((u, d), empty); dv = DV.get((u, d), empty); fl = FL.get((u, d), empty); em = EM.get((u, d), empty)
        role = roles.get(u, {})
        ppc = primary_pc.get(u, "?")
        logons = l[l["activity"] == "Logon"] if len(l) else l
        others = sorted(set(logons["pc"]) - {ppc}) if len(logons) else []
        owned = [f"{p} (assigned to {pc_owner[p]})" if p in pc_owner else p for p in others[:3]]
        conn = dv[dv["activity"] == "Connect"] if len(dv) else dv
        b = base.loc[(u, d)] if (u, d) in base.index else None
        bt = (f"USB used on {b['base_usb_day']:.0%} of previous days, after-hours logons on {b['base_after_day']:.0%} of days, "
              f"{b['base_n_logon']:.1f} logons/day") if b is not None and pd.notna(b["base_usb_day"]) else "not enough history"
        ext = 0; att = 0; maxrcpt = 0; size = 0
        if len(em):
            for _, e in em.iterrows():
                rc = [x for col in ("to", "cc", "bcc") for x in str(e[col]).split(";") if "@" in x]
                ext += any(not x.strip().endswith(DOMAIN) for x in rc)
                maxrcpt = max(maxrcpt, len(rc)); att += int(e["attachments"] or 0) > 0; size += int(e["size"] or 0)
        fnames = list(fl["filename"].astype(str).head(3)) if len(fl) else []
        exts = collections.Counter(os.path.splitext(f)[1].lower() for f in fl["filename"].astype(str)) if len(fl) else collections.Counter()
        t0 = l["date"].min() if len(l) else None; t1 = l["date"].max() if len(l) else None
        lines = [
            "Event: daily activity summary of one corporate account",
            f"Account: {u} (role: {role.get('role', '?')}, department: {role.get('department', '?')})",
            f"Date: {d} ({pd.Timestamp(d):%A})",
            f"Primary workstation: {ppc}",
            f"Logons: {len(logons)}; first logon/logoff event {t0:%H:%M}, last {t1:%H:%M}" if t0 is not None else "Logons: 0",
            f"After-hours logons (before {WORK_START}:00 or after {WORK_END}:00): {int(logons['after'].sum()) if len(logons) else 0}",
            f"Logons on other workstations: {len(others)}" + (f" ({', '.join(owned)})" if owned else ""),
            f"Removable media connections: {len(conn)}; after hours: {int(conn['after'].sum()) if len(conn) else 0}",
            f"Files copied to/from removable media: {len(fl)}; types: {', '.join(f'{k}({v})' for k, v in exts.most_common(4)) or '-'}",
            "Files: " + ("; ".join(fnames) if fnames else "-"),
            f"Emails sent: {len(em)}; with external recipients: {ext}; with attachments: {att}; max recipients in one email: {maxrcpt}; total size: {size} B",
        ]
        if a.with_http:
            h = HT.get((u, d), empty)
            rd = list(h[h["rare"]]["dom"].value_counts().head(5).index) if len(h) else []
            lines.append(f"Web requests: {len(h)}; rarely visited domains: {', '.join(rd) or '-'}")
        lines.append(f"User baseline: {bt}")
        feats = dict(n_logon=len(logons), after_logon=int(logons["after"].sum()) if len(logons) else 0,
                     other_pc=len(others), usb=len(conn), usb_after=int(conn["after"].sum()) if len(conn) else 0,
                     files=len(fl), emails=len(em), ext_emails=ext, att_emails=att, max_rcpt=maxrcpt,
                     base_usb=float(b["base_usb_day"]) if b is not None and pd.notna(b["base_usb_day"]) else -1,
                     base_after=float(b["base_after_day"]) if b is not None and pd.notna(b["base_after_day"]) else -1)
        rows.append(dict(id=f"cert-{u}-{d}", source="CERT-r4.2", label=stage, orig_label=f"scenario{sc}" if sc else "benign",
                         user=u, insider=u in insiders, state="\n".join(lines), features=feats))
    # split by user so that one insider's days are not in both dev and test
    us = sorted({r["user"] for r in rows}); rnd.shuffle(us)
    dev_users = set(us[: len(us) // 5])
    for r in rows:
        r["split"] = "dev" if r["user"] in dev_users else "test"
    rnd.shuffle(rows)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    write_jsonl(a.out, rows)
    print("saved", len(rows), "->", a.out, collections.Counter((r["split"], r["label"]) for r in rows))


if __name__ == "__main__":
    main()
