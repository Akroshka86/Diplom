param([switch]$Execute, [switch]$Resume, [string]$Python = '.venv-gpu/Scripts/python.exe')
. (Join-Path $PSScriptRoot 'common.ps1')
if (-not $Execute) { Write-Output 'Plan: train a 150-window overfit test and one inner oracle M3 fold 0. Add -Execute to start.'; return }
Invoke-V2Python -PythonArgs @('check_gpu.py','--require-cuda')
$overfitArgs = @('-m','experiments.audio_only_v2.overfit_test','--fold','0','--size','150','--device','cuda','--require-cuda','--amp')
$oracleArgs = @('-m','experiments.audio_only_v2.run','--experiment','oracle','--architecture','M3','--fold','0','--context','0.3','--pooling','center','--device','cuda','--require-cuda','--amp')
if ($Resume) { $overfitArgs += '--resume'; $oracleArgs += '--resume' }
Invoke-V2Python -PythonArgs $overfitArgs
Invoke-V2Python -PythonArgs $oracleArgs
