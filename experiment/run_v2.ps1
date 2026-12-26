# Second run (v2): instruction ablation on dev -> variant choice -> test with injection defence and hybrids.
# First-run results are copied to baseline_v1\ and left unchanged.
# Start first in a separate window (from the llama.cpp folder with models.ini):
#   llama-server --models-preset models.ini --models-max 1 --port 9999
# ~65-70 min, ~40 min more with -WithGemma. An interrupted run can be restarted.
param([switch]$WithGemma)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$ev = @("data\cert_events.jsonl", "data\cic_events.jsonl")

# 0. Freeze v1 (if not done yet)
if (-not (Test-Path "baseline_v1")) {
    New-Item -ItemType Directory "baseline_v1" | Out-Null
    foreach ($d in @("results", "report", "report_dev", "data")) { Copy-Item $d "baseline_v1\$d" -Recurse }
    Copy-Item *.py, *.ps1, README.md "baseline_v1\"
}

# 1. Kev-4B instruction ablation on dev (with injections). v1 (p1 short text) is already in baseline_v1.
$abl = @(
    @("p0", "short", "text"),      # no system instruction
    @("p3", "short", "text"),      # role only
    @("p2", "short", "text"),      # v1 + cues
    @("p1", "rich", "text"),       # v1 + detailed class descriptions
    @("p2", "rich", "text"),       # both
    @("p1", "short", "messages")   # v1, system/user as chat messages
)
foreach ($v in $abl) {
    $n = "kev-4b-$($v[0])$($v[1])" + $(if ($v[2] -eq "messages") { "-msg" } else { "" })
    python run_models.py --kind systemone --name $n --model kev-4b --prompt $v[0] --criteria $v[1] --state-mode $v[2] --split dev --inject --events $ev --out "results_ablation\$n.jsonl"
}
# same effect for the generative model with the same base
foreach ($p in @("p0", "p2")) {
    python run_models.py --kind generative --name "qwen3.5-4b-$($p)rich" --model qwen3.5-4b --prompt $p --criteria rich --split dev --inject --events $ev --out "results_ablation\qwen3.5-4b-$($p)rich.jsonl"
}
python metrics.py --results baseline_v1\results results_ablation --split dev --out report_ablation --include "kev-4b(-.*)?|qwen3.5-4b(-.*)?"

# 2. Variant choice by macro-F1 on dev (saved in results_v2\chosen_variant.txt)
$best = (python select_variant.py report_ablation\summary.csv).Trim().Split(" ")
Write-Host "Chosen on dev: $best"
$P, $C, $M = $best

# 3. Test (and dev, to train hybrids) with the chosen variant; without and with the quote defence
python run_models.py --kind systemone  --name kev-4b-v2       --model kev-4b     --prompt $P --criteria $C --state-mode $M --inject --events $ev --out results_v2\kev-4b-v2.jsonl
python run_models.py --kind systemone  --name kev-4b-v2-quote --model kev-4b     --prompt $P --criteria $C --state-mode $M --inject --defense quote --events $ev --out results_v2\kev-4b-v2-quote.jsonl
python run_models.py --kind generative --name qwen3.5-4b-v2   --model qwen3.5-4b --prompt $P --criteria $C --inject --events $ev --out results_v2\qwen3.5-4b-v2.jsonl
if ($WithGemma) {
    python run_models.py --kind generative --name gemma-4-12b-v2 --model gemma-4-12b --prompt $P --criteria $C --inject --events $ev --out results_v2\gemma-4-12b-v2.jsonl
}

# 4. Hybrids (no new LLM calls) and RF ablation without src_internal
python hybrid.py --events $ev --model-results baseline_v1\results\kev-4b.jsonl --outdir results_v2
python hybrid.py --events $ev --model-results results_v2\kev-4b-v2.jsonl --outdir results_v2
python hybrid.py --events $ev --model-results results_v2\kev-4b-v2-quote.jsonl --outdir results_v2
python baseline_ml.py --events $ev --outdir results_v2
python baseline_ml.py --events $ev --outdir results_v2 --drop src_internal --suffix=-nosrc

# 5. Metrics: v1 and v2 together
python metrics.py --results baseline_v1\results results_v2 --out report_v2_dev --split dev
python metrics.py --results baseline_v1\results results_v2 --out report_v2 --split test --tau 0.6
Write-Host "Done. Ablation: report_ablation\, v1/v2 comparison: report_v2\, chosen variant: results_v2\chosen_variant.txt"
