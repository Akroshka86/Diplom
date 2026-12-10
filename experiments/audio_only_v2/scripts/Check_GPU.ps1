param([string]$Python = '.venv-gpu/Scripts/python.exe')
. (Join-Path $PSScriptRoot 'common.ps1')
Invoke-V2Python -PythonArgs @('check_gpu.py','--imports','--require-cuda')
