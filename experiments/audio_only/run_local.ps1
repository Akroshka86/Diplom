param(
    [Parameter(Mandatory=$true)][ValidateSet('M1','M2','M3','M4','M5')][string]$Model,
    [ValidateSet('F1','F2','F3','F4')][string]$Features = 'F4',
    [ValidateRange(0.02,30.0)][double]$Context = 1.0,
    [int]$Seed = 17,
    [Parameter(Mandatory=$true)][ValidateRange(0,4)][int]$Fold,
    [string]$OutputDir = 'experiments/audio_only/local_gpu_runs',
    [ValidateSet('cuda','cpu','auto')][string]$Device = 'cuda',
    [ValidateRange(1,4096)][int]$BatchSize = 32,
    [switch]$Amp,
    [switch]$Resume,
    [string]$WavCacheDir = 'experiments/audio_only/cache',
    [string]$Python = '.venv-gpu/Scripts/python.exe'
)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
Push-Location $projectRoot
try {
    if (-not (Test-Path -LiteralPath $Python)) { throw "Python environment missing: $Python. See LOCAL_GPU_SETUP.md" }
    $contextString = $Context.ToString([Globalization.CultureInfo]::InvariantCulture)
    $runArgs = @('experiments/audio_only/run.py','--model',$Model,'--features',$Features,
        '--context',$contextString,'--seed',"$Seed",'--fold',"$Fold",'--output-dir',$OutputDir,
        '--device',$Device,'--batch-size',"$BatchSize",'--wav-cache-dir',$WavCacheDir)
    if ($Device -eq 'cuda') { $runArgs += '--require-cuda' }
    if ($Amp) { $runArgs += '--amp' }
    if ($Resume) { $runArgs += '--resume' }
    & $Python @runArgs
    if ($LASTEXITCODE -ne 0) { throw "Experiment exited with code $LASTEXITCODE" }
} finally { Pop-Location }
