<#
.SYNOPSIS
    Run t60-lab Move #2 snapshot recorder safely on Desktop Windows.
.DESCRIPTION
    Executes `.venv\Scripts\python.exe -m t60_lab.cli record` with explicit UTF-8 output
    and writes logs locally. Defaults to mock mode for safe dry runs.
#>
[CmdletBinding()]
param(
    [ValidateSet("mock", "historical", "live", "hybrid")]
    [string]$Mode = "mock",

    [string]$DataDir = "G:\My Drive\t60-lab\data",

    [string]$Leagues = "F1,SP1,D1,I1,P1,N1,B1",

    [double]$QuotaStopPct = 0.85,

    [string]$LiveLeague = "B1",

    [string]$LineupProvider = "null"
)

$ErrorActionPreference = "Stop"
$env:PYTHONUTF8 = "1"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$PythonExe = Join-Path $RepoRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $PythonExe)) {
    throw "Missing virtualenv Python at $PythonExe. Run 'uv sync --locked' first."
}

Push-Location $RepoRoot
try {
    & $PythonExe -m t60_lab.cli record `
        --mode $Mode `
        --data-dir $DataDir `
        --leagues $Leagues `
        --quota-stop-pct $QuotaStopPct `
        --live-league $LiveLeague `
        --lineup-provider $LineupProvider
    if ($LASTEXITCODE -ne 0) {
        exit $LASTEXITCODE
    }
}
finally {
    Pop-Location
}
