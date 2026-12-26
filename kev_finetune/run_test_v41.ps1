# v4.1: kev41_test predictions for the epochs chosen on val (eval\v41_selection.json). Finished steps (with report.json) are skipped.
# pwsh -File run_test_v41.ps1 -KevDir <jaredpalmer/kev clone>
param([Parameter(Mandatory = $true)][string]$KevDir, [string]$Python = "")
$ErrorActionPreference = "Stop"
$K = $PSScriptRoot; $PY = if ($Python) { $Python } else { Join-Path $KevDir ".venv\Scripts\python.exe" }
$env:PYTHONPATH = "$K\winshim"; $env:KEV_DTYPE = "bf16"
$sel = Get-Content "$K\eval\v41_selection.json" -Raw | ConvertFrom-Json
Push-Location $KevDir
try { foreach ($p in $sel.PSObject.Properties) {
  $name = "v41-s$($p.Name)-$($p.Value.epoch)"; $o = "$K\eval\$name-test"
  if (Test-Path "$o\report.json") { "already done: $name"; continue }
  if (Test-Path $o) { throw "$o already exists (published predictions). Rename the folder to recompute." }
  $ErrorActionPreference = "Continue"
  & $PY -m kev.benchmark --device cuda --run "$K\runs\$name" --data "$K\data\kev41_test.jsonl" --out $o *> "$K\eval\$name-test.log"
  if ($LASTEXITCODE) { throw "eval $name" }
  $ErrorActionPreference = "Stop"; "done: $name" } } finally { Pop-Location }
