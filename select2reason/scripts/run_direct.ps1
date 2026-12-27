param(
    [Parameter(Mandatory = $true)]
    [string]$InputFile,
    [Parameter(Mandatory = $true)]
    [string]$OutputDirectory,
    [string]$Model = "Qwen/Qwen2.5-Math-7B-Instruct",
    [string]$Endpoint = "http://127.0.0.1:8000",
    [string]$QuestionField = "problem",
    [string]$AnswerField = "answer",
    [string]$ResponseField = "solution",
    [int]$Workers = 8
)

$ErrorActionPreference = "Stop"
$projectRoot = Split-Path -Parent $PSScriptRoot
$env:PYTHONPATH = $projectRoot
New-Item -ItemType Directory -Force -Path $OutputDirectory | Out-Null

$rolloutsFile = Join-Path $OutputDirectory "rollouts.jsonl"
$labeledFile = Join-Path $OutputDirectory "difficulty_labeled.jsonl"
$selectedFile = Join-Path $OutputDirectory "select2reason_direct_top10.jsonl"
$rankingFile = Join-Path $OutputDirectory "select2reason_direct_ranking.jsonl"

python -m select2reason.cli rollout `
  --input $InputFile `
  --output $rolloutsFile `
  --endpoint $Endpoint `
  --model $Model `
  --question-field $QuestionField `
  --rollouts 4 `
  --workers $Workers
if ($LASTEXITCODE -ne 0) { throw "Rollout stage failed with exit code $LASTEXITCODE" }

python -m select2reason.cli label `
  --input $rolloutsFile `
  --output $labeledFile `
  --answer-field $AnswerField
if ($LASTEXITCODE -ne 0) { throw "Difficulty labeling failed with exit code $LASTEXITCODE" }

python -m select2reason.cli select `
  --input $labeledFile `
  --output $selectedFile `
  --ranking-output $rankingFile `
  --difficulty-field difficulty `
  --response-field $ResponseField `
  --fraction 0.10 `
  --weight 0.25
if ($LASTEXITCODE -ne 0) { throw "Joint selection failed with exit code $LASTEXITCODE" }

Write-Output "Selected data: $selectedFile"
Write-Output "Full ranking: $rankingFile"
