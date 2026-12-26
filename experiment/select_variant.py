"""Picks the Kev-4B instruction variant by macro-F1 on dev.

  python select_variant.py report_ablation/summary.csv   ->  prints "<prompt> <criteria> <state-mode>"
The selection table is saved to results_v2/chosen_variant.txt."""
import sys, os, pandas as pd

VARIANTS = {"kev-4b": ("p1", "short", "text")}  # v1
for p in ["p0", "p1", "p2", "p3"]:
    for c in ["short", "rich"]:
        VARIANTS[f"kev-4b-{p}{c}"] = (p, c, "text")
        VARIANTS[f"kev-4b-{p}{c}-msg"] = (p, c, "messages")

s = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else "report_ablation/summary.csv")
s = s[s["model"].isin(VARIANTS)].sort_values(["macro_f1", "balanced_acc"], ascending=False)
best = s.iloc[0]["model"]
os.makedirs("results_v2", exist_ok=True)
with open("results_v2/chosen_variant.txt", "w", encoding="utf-8") as f:
    f.write(s[["model", "macro_f1", "balanced_acc", "TPR_attack", "FPR_attack"]].to_string(index=False) + f"\n\nchosen: {best}\n")
print(*VARIANTS[best])
