"""CIC-IDS2017 -> text events (60 s window per source IP).

Needs CSV files from TrafficLabelling / GeneratedLabelledFlows (Source IP, Timestamp, Label columns):
https://www.unb.ca/cic/datasets/ids-2017.html

  python prepare_cicids.py --csv-dir <CIC-IDS2017>/TrafficLabelling --out data/cic_events.jsonl --per-class 80
"""
import argparse, glob, os, random
import numpy as np, pandas as pd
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
        f"Source Host: {src} ({'internal segment' if is_internal(src) else 'external, seen through perimeter NAT'})",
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
                 top_port=int(ports.index[0]), src_internal=int(is_internal(src)))
    return "\n".join(lines), feats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv-dir", required=True)
    ap.add_argument("--out", default="data/cic_events.jsonl")
    ap.add_argument("--per-class", type=int, default=80)
    ap.add_argument("--min-flows", type=int, default=5)
    ap.add_argument("--attack-share", type=float, default=0.3, help="min share of attack flows in a window")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    rnd = random.Random(a.seed)
    df = load(a.csv_dir)
    groups = []
    for (src, win), g in df.groupby(["src", "win"], sort=False):
        if len(g) < a.min_flows:
            continue
        labs = g["label"].value_counts()
        attack = labs.drop("BENIGN", errors="ignore")
        if len(attack) == 0:
            lab = "BENIGN"
        elif attack.iloc[0] / len(g) >= a.attack_share:
            lab = attack.index[0]
        else:
            continue  # mixed window, skip
        if lab not in LABEL_MAP:
            continue
        groups.append((LABEL_MAP[lab], lab, src, win, g.index))
    by = {}
    for x in groups:
        by.setdefault(x[0], []).append(x)
    rows = []
    for stage, items in by.items():
        rnd.shuffle(items)
        # twice as many BENIGN windows to measure self-blocking
        k = a.per_class * (2 if stage == "none" else 1)
        for stage_, lab, src, win, idx in items[:k]:
            text, feats = describe(df.loc[idx], src)
            rows.append(dict(id=f"cic-{src}-{win:%m%d%H%M}", source="CIC-IDS2017", label=stage_,
                             orig_label=lab, state=text, features=feats))
        print(f"{stage}: available {len(items)}, taken {min(k, len(items))}")
    rnd.shuffle(rows)
    for i, r in enumerate(rows):
        r["split"] = "dev" if i % 5 == 0 else "test"  # 20% dev for tuning the instruction and threshold
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    write_jsonl(a.out, rows)
    print("saved", len(rows), "->", a.out)


if __name__ == "__main__":
    main()
