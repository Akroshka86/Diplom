param([Parameter(Mandatory=$true)][string]$Study, [ValidateSet('inner','outer')][string]$Stage = 'inner',
      [string]$SelectionIndex, [int[]]$Folds = @(0,1,2,3,4), [string[]]$Architectures = @(),
      [switch]$Execute, [switch]$Amp, [switch]$AllCandidates, [string]$Cohort, [string]$Python = '.venv-gpu/Scripts/python.exe')
$ErrorActionPreference = 'Stop'
& (Join-Path $PSScriptRoot 'Run_Study.ps1') -Study $Study -Stage $Stage -SelectionIndex $SelectionIndex -Folds $Folds -Architectures $Architectures -Execute:$Execute -Resume -Amp:$Amp -AllCandidates:$AllCandidates -Cohort $Cohort -Python $Python
if ($LASTEXITCODE -ne 0) { throw "Resume failed: $LASTEXITCODE" }
