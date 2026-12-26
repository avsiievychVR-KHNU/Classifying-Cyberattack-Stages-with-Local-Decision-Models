"""v4.1 (20.12.2026), CERT r4.2 -> user-day events. Changes from v4:
1) data_exfiltration only for scenario 1 and 2 days that have a USB (device) event in the CERT answers. Other answer days
   (job sites, email, logon only) are dropped, neither as attack nor as benign;
2) test: the same users and the same benign and lateral days as in v2; exfiltration is every test-user day under the new rule.
Otherwise as in v4: val = 15 % of users, scenario 3 outside test all in train, 50 % hard benign days, "USB habit today" line.

  python prepare_cert_v41.py --root ../inputData/cert/r4.2 --answers ../inputData/cert/answers/answers --out data/cert_events_v41.jsonl
"""
import argparse, datetime, glob, json, os, random, re, collections
import sys
import pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "experiment"))
from common import write_jsonl

SPLITS = ("train", "val", "test")
RARE, MORE = 0.10, 1.5   # thresholds for "unusual" and "more than usual"
FRACS = (0.60, 0.15, 0.25)


def assign(items, rnd):
    """Deterministic train/calib/test split in FRACS proportions."""
    items = sorted(items); rnd.shuffle(items)
    n = len(items); a = round(n * FRACS[0]); b = a + round(n * FRACS[1])
    return {x: ("train" if i < a else "calib" if i < b else "test") for i, x in enumerate(items)}


def quotas(s):
    return dict(zip(SPLITS, (int(x) for x in s.split(","))))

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
        return "data_exfiltration" if "device" in types else None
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
    ap.add_argument("--benign", default="650,100,0", help="benign days in train,val (test comes from v2)")
    ap.add_argument("--max-per-class", default="1000,1000,1000", help="attack days per class in train,val (even across insiders)")
    ap.add_argument("--with-http", action="store_true")
    ap.add_argument("--hard-frac", type=float, default=0.5, help="share of hard benign days")
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--test-from", default="data/cert_events_v2.jsonl")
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
    g = daily.groupby("user")["usb"]
    n_usb = daily.groupby("user")["usb_day"].transform(lambda s: s.shift(1).rolling(60, min_periods=5).sum())
    daily["base_usb_conn"] = g.transform(lambda s: s.shift(1).rolling(60, min_periods=5).sum()) / n_usb.where(n_usb > 0)
    base = daily.set_index(["user", "day"])

    attack_keys = []
    for (u, d), (sc, types, kl) in ans_days.items():
        st = stage_of(sc, types, kl, a.with_http)
        if st:
            attack_keys.append(((u, d), st, sc))
    # user split: insiders stratified by scenario, the rest separately
    user_split = {}
    for sc in sorted(ins["scenario"].unique()):
        user_split.update(assign(set(ins[ins["scenario"] == sc]["user"]), rnd))
    user_split.update(assign(set(daily["user"]) - set(user_split), rnd))
    # test users as in v2; the rest (v2 train+calib) is split 85/15 into train/val with a separate generator
    rnd3 = random.Random(a.seed + 1)
    def resplit(us):
        us = sorted(us); rnd3.shuffle(us); k = round(len(us) * (1 - a.val_frac))
        return {u: ("train" if i < k else "val") for i, u in enumerate(us)}
    groups = [set(ins[ins["scenario"] == sc]["user"]) for sc in sorted(ins["scenario"].unique())]
    groups.append(set(user_split) - set().union(*groups))
    for g in groups:
        user_split.update(resplit([u for u in g if user_split.get(u) in ("train", "calib")]))
    for u in ins[ins["scenario"] == 3]["user"]:
        if user_split[u] != "test": user_split[u] = "train"
    max_pc, n_benign = quotas(a.max_per_class), quotas(a.benign)
    # cap evenly across insiders so that one user does not dominate a class (per part)
    capped = []
    for sp in SPLITS:
        for st in sorted({s for _, s, _ in attack_keys}):
            per_user = collections.defaultdict(list)
            for k in attack_keys:
                if k[1] == st and user_split.get(k[0][0]) == sp:
                    per_user[k[0][0]].append(k)
            for v in per_user.values():
                v.sort(key=lambda k: k[0][1]); rnd.shuffle(v)
            users_ = sorted(per_user); rnd.shuffle(users_); take = []
            while len(take) < max_pc[sp] and any(per_user.values()):
                for u in users_:
                    if per_user[u] and len(take) < max_pc[sp]:
                        take.append(per_user[u].pop())
            capped += take
    attack_keys = capped
    attack_set = {k for k, _, _ in ans_days_keys(ans_days)}
    cand = daily[["user", "day", "usb", "after"]]
    cand = [(r.user, r.day, r.usb > 0 or r.after > 0) for r in cand.itertuples() if (r.user, r.day) not in attack_set]
    benign_keys = []
    for sp in SPLITS:
        cs = [c for c in cand if user_split[c[0]] == sp]
        hard = [c for c in cs if c[2]]
        easy = [c for c in cs if not c[2]]
        rnd.shuffle(hard); rnd.shuffle(easy)
        nb = round(n_benign[sp] * a.hard_frac)
        benign_keys += [((u, d), "none", 0) for u, d, _ in hard[:nb] + easy[:n_benign[sp] - nb]]
    v2_test = {r["id"]: r for r in map(json.loads, open(a.test_from, encoding="utf-8")) if r["split"] == "test"}
    test_keys = [((r["user"], datetime.date.fromisoformat(r["id"][-10:])), r["label"], int(r["orig_label"][8:]) if r["orig_label"] != "benign" else 0)
                 for r in v2_test.values() if r["label"] != "data_exfiltration"]
    assert all(user_split[k[0]] == "test" for k, _, _ in test_keys)
    have = {k for k, _, _ in test_keys}
    keys = [k for k in attack_keys if k[0] not in have] + benign_keys + test_keys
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
        p_usb = float(b["base_usb_day"]) if b is not None and pd.notna(b["base_usb_day"]) else None
        typ = float(b["base_usb_conn"]) if p_usb else None
        ratio = len(conn) / typ if typ else -1
        if not len(conn): habit, hcode = "no removable media today", 0
        elif p_usb is None: habit, hcode = "unknown, not enough history for this user", 1
        elif p_usb < RARE: habit, hcode = f"UNUSUAL, this user almost never connects USB ({p_usb:.0%} of previous days)", 4
        elif ratio >= MORE: habit, hcode = f"HIGHER THAN USUAL, {len(conn)} connections vs {typ:.1f} on this user's typical USB day", 3
        else: habit, hcode = f"usual for this user, {len(conn)} connections vs {typ:.1f} on a typical USB day", 2
        lines.append(f"USB habit today: {habit}")
        feats = dict(n_logon=len(logons), after_logon=int(logons["after"].sum()) if len(logons) else 0,
                     other_pc=len(others), usb=len(conn), usb_after=int(conn["after"].sum()) if len(conn) else 0,
                     files=len(fl), emails=len(em), ext_emails=ext, att_emails=att, max_rcpt=maxrcpt,
                     base_usb=float(b["base_usb_day"]) if b is not None and pd.notna(b["base_usb_day"]) else -1,
                     base_after=float(b["base_after_day"]) if b is not None and pd.notna(b["base_after_day"]) else -1,
                     usb_habit=hcode, usb_ratio=float(ratio))
        rows.append(dict(id=f"cert-{u}-{d}", source="CERT-r4.2", label=stage, orig_label=f"scenario{sc}" if sc else "benign",
                         user=u, insider=u in insiders, state="\n".join(lines), features=feats))
    # split by user (defined above) so that one user's days are not in two parts
    for r in rows:
        r["split"] = user_split[r["user"]]
    for r in rows:  # test: same text as v2 plus one new line
        if r["split"] == "test":
            o = v2_test.get(r["id"])
            if o is None: continue
            assert r["label"] == o["label"] and r["state"].rsplit("\n", 1)[0] == o["state"], r["id"]
    assert all(r["features"]["usb"] > 0 for r in rows if r["label"] == "data_exfiltration"), "exfiltration without USB"
    assert len({r["id"] for r in rows}) == len(rows)
    rnd.shuffle(rows)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    write_jsonl(a.out, rows)
    print("saved", len(rows), "->", a.out, collections.Counter((r["split"], r["label"]) for r in rows))


if __name__ == "__main__":
    main()
