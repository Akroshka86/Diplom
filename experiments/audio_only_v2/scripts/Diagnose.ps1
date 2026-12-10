param([string]$Python = '.venv-gpu/Scripts/python.exe', [switch]$Metadata)
. (Join-Path $PSScriptRoot 'common.ps1')
Invoke-V2Python -PythonArgs @('-m','compileall','-q','experiments/audio_only_v2')
Invoke-V2Python -PythonArgs @('-m','unittest','discover','-s','experiments/audio_only_v2/tests','-p','test_*.py','-v')
if ($Metadata) { Invoke-V2Python -PythonArgs @('-m','experiments.audio_only_v2.audit') }
