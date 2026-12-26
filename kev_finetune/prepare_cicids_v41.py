"""v4.1 (20.12.2026), CIC-IDS2017. Changes from v4: no "Source Host" line (IP and internal/external) and no src_internal feature;
no 0/20/40 s offsets (attack times in the CSV are minute-precise, so offsets gave exact copies). Train/val/test boundaries are unchanged.

  python prepare_cicids_v41.py --csv-dir ../inputData/CIC-IDS2017/TrafficLabelling --out data/cic_events_v41.jsonl
"""
import argparse, glob, os, random
import numpy as np, pandas as pd
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "experiment"))
from common import write_jsonl

LABEL_MAP = {
    "BENIGN": "none",
    "PortScan": "reconnaissance",
    "FTP-Patator": "credential_access", "SSH-Patator": "credential_access",
    "Web Attack Brute Force": "credential_access",
    "Infiltration": "lateral_movement",
    "DoS Hulk": "denial_of_service", "DoS GoldenEye": "denial_of_service",
    "DoS slowloris": "denial_of_service", "DoS Slowhttptest": "denial_of_service", "DDoS": "denial_of_service",
}
SERVICES = {21: "FTP", 22: "SSH", 80: "HTTP", 443: "HTTPS", 53: "DNS", 139: "NetBIOS", 445: "SMB",
            3389: "RDP", 88: "Kerberos", 389: "LDAP", 123: "NTP", 25: "SMTP", 8080: "HTTP-alt", 137: "NetBIOS-NS"}
COLS = {"Source IP": "src", "Destination IP": "dst", "Destination Port": "dport", "Protocol": "proto",
        "Timestamp": "ts", "Flow Duration": "dur", "Total Fwd Packets": "fpk", "Total Backward Packets": "bpk",
        "Total Length of Fwd Packets": "fby", "Total Length of Bwd Packets": "bby", "SYN Flag Count": "syn",
        "RST Flag Count": "rst", "Label": "label"}


def norm_label(s):
    s = str(s).replace("\x96", " ").replace("–", " ").replace("\ufffd", " ")
    s = " ".join(s.split())
    return "Web Attack Brute Force" if s.startswith("Web Attack") and "Brute" in s else s


def load(csv_dir):
    frames = []
    for f in sorted(glob.glob(os.path.join(csv_dir, "*.csv"))):
        df = pd.read_csv(f, encoding="latin1", low_memory=False, skipinitialspace=True)
        df.columns = [c.strip() for c in df.columns]
        if "Source IP" not in df.columns:
            raise SystemExit(f"{f}: no Source IP column. Use CSV files from TrafficLabelling/GeneratedLabelledFlows, not MachineLearningCVE.")
        df = df[list(COLS)].rename(columns=COLS).dropna(subset=["src", "ts", "label"])
        df["label"] = df["label"].map(norm_label)
        df["day"] = os.path.basename(f).split("-")[0]
        frames.append(df)
        print(f, len(df))
    df = pd.concat(frames, ignore_index=True)
    df["ts"] = pd.to_datetime(df["ts"], dayfirst=True, errors="coerce")
    df = df.dropna(subset=["ts"])
    for c in ["dport", "proto", "dur", "fpk", "bpk", "fby", "bby", "syn", "rst"]:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)
    df["win"] = df["ts"].dt.floor("min")
    return df


def is_internal(ip):
    # in CIC-IDS2017, 172.16.0.1 is the firewall inside interface (NAT of external traffic)
    return ip.startswith("192.168.") or ip.startswith("10.")


def describe(g, src):
    n = len(g)
    ports = g["dport"].astype(int).value_counts()
    top = ", ".join(f"{p}/{SERVICES.get(p, 'port')}({c})" for p, c in ports.head(5).items())
    proto = {6: "TCP", 17: "UDP", 0: "other"}
    pmix = ", ".join(f"{proto.get(int(k), str(int(k)))} {v / n:.0%}" for k, v in g["proto"].value_counts().items())
    tiny = ((g["fpk"] + g["bpk"]) <= 3).mean()
    durs = g["dur"] / 1e6
    hosts_int = sum(is_internal(d) for d in g["dst"].unique())
    lines = [
        f"Event: aggregated network flows from one source over 60 s",
        # no time of day: CIC-IDS2017 timestamps are 12-hour without AM/PM
        f"Flows: {n}; flows/s: {n / 60:.1f}",
        f"Distinct destination hosts: {g['dst'].nunique()} (internal: {hosts_int}); distinct destination ports: {ports.size}",
        f"Top destination ports: {top}",
        f"Protocols: {pmix}",
        f"Bytes sent: {int(g['fby'].sum())}; bytes received: {int(g['bby'].sum())}; mean bytes per flow: {(g['fby'] + g['bby']).mean():.0f}",
        f"Mean flow duration: {durs.mean():.2f} s; flows with <=3 packets: {tiny:.0%}",
    ]
    feats = dict(n_flows=n, n_dst=g["dst"].nunique(), n_dport=ports.size, bytes_out=float(g["fby"].sum()),
                 bytes_in=float(g["bby"].sum()), mean_dur=float(durs.mean()), tiny_frac=float(tiny),
                 top_port=int(ports.index[0]))
    return "\n".join(lines), feats


SPLITS = ("train", "val", "test")
VAL = 0.15
FRACS = (0.60, 0.15, 0.25)


def window_groups(df, offset_s, min_flows, attack_share, min_infil=None):
    """(stage, orig_label, src, win_start, index) for 60 s windows shifted by offset_s."""
    off = pd.Timedelta(seconds=offset_s)
    win = (df["ts"] - off).dt.floor("min") + off
    out = []
    for (src, w), g in df.groupby([df["src"], win], sort=False):
        if len(g) < min(min_flows, min_infil or min_flows):
            continue
        labs = g["label"].value_counts()
        attack = labs.drop("BENIGN", errors="ignore")
        if len(attack) == 0:
            lab = "BENIGN"
        elif attack.iloc[0] / len(g) >= attack_share:
            lab = attack.index[0]
        else:
            continue
        if lab != "Infiltration" and len(g) < min_flows:
            continue
        if lab in LABEL_MAP:
            out.append((LABEL_MAP[lab], lab, src, w, g.index))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv-dir", required=True)
    ap.add_argument("--out", default="data/cic_events_v41.jsonl")
    ap.add_argument("--min-flows-infil", type=int, default=2)
    ap.add_argument("--benign", default="650,75,0", help="benign windows in train,val (test comes from v2)")
    ap.add_argument("--min-flows", type=int, default=5)
    ap.add_argument("--attack-share", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    rnd = random.Random(a.seed)
    nben = dict(zip(SPLITS, (int(x) for x in a.benign.split(","))))
    df = load(a.csv_dir)
    base = window_groups(df, 0, a.min_flows, a.attack_share, a.min_flows_infil)
    # time boundaries for each original attack type
    bounds = {}
    for lab in sorted({x[1] for x in base} - {"BENIGN"}):
        ts = sorted(x[3] for x in base if x[1] == lab)
        if lab == "Infiltration":  # not in v2-test; all in train
            n = len(ts); ib = ia = n
        else:  # test boundary as in v2 (same windows from --min-flows), 85/15 before it
            tv = sorted(x[3] for x in base if x[1] == lab and len(x[4]) >= a.min_flows)
            n = len(tv); ib = round(n * FRACS[0]) + round(n * FRACS[1]); ia = ib - max(1, round(ib * VAL)); ts = tv
        ta = ts[ia] if ia < n else ts[-1] + pd.Timedelta(minutes=1)
        tb = ts[ib] if ib < n else ts[-1] + pd.Timedelta(minutes=1)
        bounds[lab] = (ta, tb)
    picked = {sp: [] for sp in SPLITS}
    for x in base:
        if x[1] == "BENIGN":
            continue
        ta, tb = bounds[x[1]]
        sp = "train" if x[3] + pd.Timedelta(minutes=1) <= ta else "val" if ta <= x[3] < tb else "test" if x[3] >= tb else None
        if sp == "train":
            continue  # train windows are collected below with all offsets
        if sp:
            picked[sp].append(x)
    seen = set()
    for off in (0,):
        for x in (base if off == 0 else window_groups(df, off, a.min_flows, a.attack_share, a.min_flows_infil)):
            if x[1] == "BENIGN":
                continue
            ta, _ = bounds[x[1]]
            if x[3] + pd.Timedelta(minutes=1) <= ta and (x[2], x[3]) not in seen:
                seen.add((x[2], x[3])); picked["train"].append(x)
    # benign: day-hour blocks
    blocks = sorted({(x[3].date(), x[3].hour) for x in base if x[1] == "BENIGN"}); rnd.shuffle(blocks)
    nb = len(blocks); ib = round(nb * FRACS[0]) + round(nb * FRACS[1]); ia = round(ib * (1 - VAL))
    bsplit = {b: ("train" if i < ia else "val" if i < ib else "test") for i, b in enumerate(blocks)}
    ben = {sp: [] for sp in SPLITS}
    for x in base:
        if x[1] == "BENIGN":
            ben[bsplit[(x[3].date(), x[3].hour)]].append(x)
    for sp in SPLITS:
        rnd.shuffle(ben[sp]); picked[sp] += ben[sp][:nben[sp]]
    rows = []
    for sp in ("train", "val"):
        for stage, lab, src, win, idx in picked[sp]:
            text, feats = describe(df.loc[idx], src)
            rows.append(dict(id=f"cic-{src}-{win:%m%d%H%M%S}", source="CIC-IDS2017", label=stage, orig_label=lab,
                             state=text, features=feats, split=sp, window_start=str(win)))
    rnd.shuffle(rows)
    import collections
    print(collections.Counter((r["split"], r["label"]) for r in rows))
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    write_jsonl(a.out, rows)
    print("saved", len(rows), "->", a.out)


if __name__ == "__main__":
    main()
