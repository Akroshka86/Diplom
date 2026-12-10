param([string]$OutputDir, [int]$Bootstrap = 1000, [int]$ErrorPlots = 10,
      [string]$Python = '.venv-gpu/Scripts/python.exe')
. (Join-Path $PSScriptRoot 'common.ps1')
$reportArgs = @('-m','experiments.audio_only_v2.generate_report','--bootstrap',"$Bootstrap",'--error-plots',"$ErrorPlots")
if ($OutputDir) { $reportArgs += @('--output-dir',$OutputDir) }
Invoke-V2Python -PythonArgs $reportArgs
