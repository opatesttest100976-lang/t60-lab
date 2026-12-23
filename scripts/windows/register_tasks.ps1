<#
.SYNOPSIS
    Register Windows Task Scheduler jobs for t60-lab Move #2 snapshot recording.
.DESCRIPTION
    Supports -WhatIf preview so nothing is modified until you review the schedule.
    Recommended sleep guard (run in elevated PowerShell):
      powercfg /change standby-timeout-ac 0
#>
[CmdletBinding(SupportsShouldProcess = $true)]
param(
    [ValidateSet("mock", "historical", "live", "hybrid")]
    [string]$Mode = "hybrid",

    [string]$DataDir = "G:\My Drive\t60-lab\data",

    [string]$TaskPrefix = "t60-lab-move2",

    [string]$DailyStartTime = "09:00",

    [switch]$ShowPowerTip
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$RunnerScript = Join-Path $RepoRoot "scripts\windows\run_recorder.ps1"

if ($ShowPowerTip) {
    Write-Host "Power tip (elevated PowerShell): powercfg /change standby-timeout-ac 0"
}

$TaskName = "$TaskPrefix-$Mode"
$CleanDataDir = $DataDir.TrimEnd('\', '/')
$ArgLine = "-NoProfile -ExecutionPolicy Bypass -File `"$RunnerScript`" -Mode $Mode -DataDir `"$CleanDataDir`""
$Action = New-ScheduledTaskAction -Execute "powershell.exe" -Argument $ArgLine -WorkingDirectory $RepoRoot
$Trigger = New-ScheduledTaskTrigger -Daily -At $DailyStartTime
$Settings = New-ScheduledTaskSettingsSet `
    -StartWhenAvailable `
    -WakeToRun `
    -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries

if ($PSCmdlet.ShouldProcess($TaskName, "Register daily Scheduled Task at $DailyStartTime")) {
    Register-ScheduledTask `
        -TaskName $TaskName `
        -Action $Action `
        -Trigger $Trigger `
        -Settings $Settings `
        -Description "t60-lab Move #2 research snapshot recorder (paper/research only)." `
        -Force | Out-Null
    Write-Host "Registered task '$TaskName' -> $RunnerScript ($DataDir)"
}
