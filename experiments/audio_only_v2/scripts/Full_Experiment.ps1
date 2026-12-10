param([Parameter(Mandatory=$true)][string]$SelectionIndex, [switch]$Execute, [switch]$Resume,
      [string]$Cohort, [string]$Python = '.venv-gpu/Scripts/python.exe')
$ErrorActionPreference = 'Stop'
& (Join-Path $PSScriptRoot 'Run_Study.ps1') -Study final -Stage outer -SelectionIndex $SelectionIndex -Execute:$Execute -Resume:$Resume -Cohort $Cohort -Python $Python
if ($LASTEXITCODE -ne 0) { throw "Full experiment failed: $LASTEXITCODE" }
