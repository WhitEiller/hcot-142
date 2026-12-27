$ErrorActionPreference = "Stop"
$projectRoot = Split-Path -Parent $PSScriptRoot
$env:PYTHONPATH = $projectRoot

python -m select2reason.cli label `
  --input "$projectRoot/examples/tiny_pool.jsonl" `
  --output "$projectRoot/outputs/tiny_labeled.jsonl"

python -m select2reason.cli select `
  --input "$projectRoot/outputs/tiny_labeled.jsonl" `
  --output "$projectRoot/outputs/tiny_selected.jsonl" `
  --ranking-output "$projectRoot/outputs/tiny_ranking.jsonl" `
  --count 2

Get-Content "$projectRoot/outputs/tiny_selected.jsonl"

