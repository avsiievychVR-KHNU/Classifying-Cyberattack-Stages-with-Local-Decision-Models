# Kev v4.1 (3 seeds) on LMDG events, no fine-tuning. Needs LMDG_DIR. Finished steps are skipped.
# pwsh -File run_kev_lmdg.ps1 -KevDir <jaredpalmer/kev clone>
param([Parameter(Mandatory = $true)][string]$KevDir, [string]$Python = "")
$ErrorActionPreference = "Stop"
$K = Split-Path $PSScriptRoot; $O = "$env:LMDG_DIR\eval"; $PY = if ($Python) { $Python } else { Join-Path $KevDir ".venv\Scripts\python.exe" }
$env:PYTHONPATH = "$K\winshim"; $env:KEV_DTYPE = "bf16"; New-Item -ItemType Directory -Force $O | Out-Null
$sel = Get-Content "$K\eval\v41_selection.json" -Raw | ConvertFrom-Json
Push-Location $KevDir
try { foreach ($p in $sel.PSObject.Properties) { foreach ($v in "A","B") {
  $name = "v41-s$($p.Name)-$($p.Value.epoch)"; $d = "$O\$name-$v"
  if (Test-Path "$d\report.json") { "already done: $name $v"; continue }
  $ErrorActionPreference = "Continue"
  & $PY -m kev.benchmark --device cuda --run "$K\runs\$name" --data "$env:LMDG_DIR\events\kev_lmdg_$v.jsonl" --out $d *> "$d.log"
  if ($LASTEXITCODE) { throw "eval $name $v" }
  $ErrorActionPreference = "Stop"; "done: $name $v" } } } finally { Pop-Location }
