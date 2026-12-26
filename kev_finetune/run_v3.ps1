# Kev-4B + LoRA on data\kev3_train.jsonl: several seeds x 2 epochs, each epoch evaluated on kev3_calib and kev3_test.
# Finished steps are skipped, so an interrupted run can be restarted.
# powershell -ExecutionPolicy Bypass -File run_v3.ps1 -KevDir <jaredpalmer/kev clone> -Seeds 1,2,3
param(
  [Parameter(Mandatory = $true)][string]$KevDir,
  [int[]]$Seeds = @(1, 2, 3),
  [string]$Python = ""
)
$ErrorActionPreference = "Stop"
$K = $PSScriptRoot
$PY = if ($Python) { $Python } else { Join-Path $KevDir ".venv\Scripts\python.exe" }
$env:PYTHONPATH = "$K\winshim"; $env:KEV_DTYPE = "bf16"
Set-Location $KevDir
function Train($out, $init, $seed) {
  if (Test-Path "$out\adapter_model.safetensors") { return }
  & $PY -m kev.train --device cuda --data "$K\data\kev3_train.jsonl" --base Qwen/Qwen3.5-4B-Base --init_from $init `
    --lr 2e-5 --batch 1 --accum 8 --dtype bf16 --weights_dtype bf16 --checkpointing 1 --epochs 1 --seed $seed --out $out *> "$out.log"
  if ($LASTEXITCODE) { throw "train $out" }
}
function Eval($run, $name, $split) {
  $o = "$K\eval\$name-$split"
  if (Test-Path "$o\predictions.jsonl") { if ((Get-Content "$o\predictions.jsonl" | Measure-Object -Line).Lines -gt 0 -and (Test-Path "$o\report.json")) { return } }
  & $PY -m kev.benchmark --device cuda --run $run --data "$K\data\kev3_$split.jsonl" --out $o *> "$K\eval-$name-$split.log"
  if ($LASTEXITCODE) { throw "eval $name $split" }
}
foreach ($s in $Seeds) {
  $e1 = "$K\runs\v3-s$s-e1"; $e2 = "$K\runs\v3-s$s-e2"
  Train $e1 "jaredpalmer/kev-4b" $s
  Eval $e1 "v3-s$s-e1" "calib"; Eval $e1 "v3-s$s-e1" "test"
  Train $e2 $e1 ($s + 100)
  Eval $e2 "v3-s$s-e2" "calib"; Eval $e2 "v3-s$s-e2" "test"
  "seed $s done $(Get-Date)" | Out-File -Append "$K\runs\v3-progress.txt"
}
