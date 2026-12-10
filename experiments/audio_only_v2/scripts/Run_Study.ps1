param(
    [Parameter(Mandatory=$true)][ValidateSet('oracle','pooling','context','training','two_stage','final','features','wav2vec')][string]$Study,
    [ValidateSet('inner','outer')][string]$Stage = 'inner',
    [int[]]$Folds = @(0,1,2,3,4),
    [string[]]$Architectures = @(),
    [string]$SelectionIndex,
    [string]$Cohort,
    [switch]$Execute, [switch]$Resume, [switch]$Amp, [switch]$AllCandidates,
    [string]$Python = '.venv-gpu/Scripts/python.exe'
)
. (Join-Path $PSScriptRoot 'common.ps1')
$studyArgs = @('-m','experiments.audio_only_v2.sweep','--experiment',$Study,'--stage',$Stage,'--device','cuda','--require-cuda','--fold')
$studyArgs += @($Folds | ForEach-Object { "$_" })
if ($Architectures.Count) { $studyArgs += '--architectures'; $studyArgs += $Architectures }
if ($SelectionIndex) { $studyArgs += @('--selection-index',$SelectionIndex) }
if ($Cohort) { $studyArgs += @('--cohort',$Cohort) }
if ($Execute) { $studyArgs += '--execute' }
if ($Resume) { $studyArgs += '--resume' }
if ($Amp) { $studyArgs += '--amp' }
if ($AllCandidates) { $studyArgs += '--all-candidates' }
Invoke-V2Python -PythonArgs $studyArgs
