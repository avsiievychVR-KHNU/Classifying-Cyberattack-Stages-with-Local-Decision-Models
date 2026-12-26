# First run: all models, baselines, metrics.
# Start first in a separate window (from the llama.cpp folder with models.ini):
#   llama-server --models-preset models.ini --models-max 1 --port 9999
# An interrupted run can be restarted: each script resumes where it stopped.

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$ev = @("data\cert_events.jsonl", "data\cic_events.jsonl")

# 1. Decision models (System One), 3 repeats to check determinism
foreach ($m in @("kev-4b", "julia-1", "laya")) {
    python run_models.py --kind systemone --name $m --model $m --events $ev --out "results\$m.jsonl" --repeats 3 --inject
}
# 2. 4B decision models in BF16 (same precision), 1 repeat
foreach ($m in @("lev", "kev-4b-bf16")) {
    python run_models.py --kind systemone --name $m --model $m --events $ev --out "results\$m.jsonl" --inject
}
# 3. Generative models (schema-constrained JSON)
foreach ($m in @("qwen3.5-4b", "gemma-4-12b")) {
    python run_models.py --kind generative --name $m --model $m --events $ev --out "results\$m.jsonl" --inject
}
# 4. Baselines
python baseline_ml.py --events $ev --outdir results
# 5. Metrics: dev to choose tau, then test
python metrics.py --results results --out report_dev --split dev
python metrics.py --results results --out report --split test --tau 0.6
Write-Host "Done. Results in report\ and report_dev\"
