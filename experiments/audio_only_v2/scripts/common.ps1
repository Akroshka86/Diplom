$ErrorActionPreference = 'Stop'
$script:V2Root = Split-Path (Split-Path (Split-Path $PSScriptRoot -Parent) -Parent) -Parent
$script:V2Python = if ([IO.Path]::IsPathRooted($Python)) { $Python } else { Join-Path $script:V2Root $Python }
function Invoke-V2Python {
    param([string[]]$PythonArgs)
    if (-not (Test-Path -LiteralPath $script:V2Python)) { throw "Python missing: $script:V2Python. See LOCAL_GPU_SETUP.md" }
    Push-Location $script:V2Root
    try {
        & $script:V2Python @PythonArgs
        if ($LASTEXITCODE -ne 0) { throw "Python exited with code $LASTEXITCODE" }
    } finally { Pop-Location }
}
