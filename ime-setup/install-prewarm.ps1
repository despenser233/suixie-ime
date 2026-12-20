#Requires -Version 3.0
<#
.SYNOPSIS
    Install (or remove) the per-user Suixie PIME prewarm startup shortcut.

.DESCRIPTION
    The shortcut runs ime-setup\prewarm_pime.py with the PIME-bundled pythonw
    at user logon.  It connects to PIMELauncher and keeps the Suixie backend,
    Rime and the AI worker warm, so the first keystroke does not pay the cold
    startup cost (and does not hit the TSF client's 2-second activation timeout).

.PARAMETER Root
    Suixie project root.  Defaults to the parent of this script's directory.

.PARAMETER Remove
    Remove the startup shortcut instead of creating it.
#>
[CmdletBinding()]
param(
    [string]$Root = (Split-Path -Parent $PSScriptRoot),
    [switch]$Remove
)

$ErrorActionPreference = 'Stop'
$linkName = 'Suixie PIME Prewarm.lnk'
$startup = [Environment]::GetFolderPath('Startup')
$linkPath = Join-Path $startup $linkName
$wsh = New-Object -ComObject WScript.Shell

if ($Remove) {
    if (Test-Path -LiteralPath $linkPath) {
        Remove-Item -LiteralPath $linkPath -Force
        Write-Host "Removed $linkPath"
    } else {
        Write-Host "Not present: $linkPath"
    }
    exit 0
}

$script = Join-Path $PSScriptRoot 'prewarm_pime.py'
if (-not (Test-Path -LiteralPath $script)) {
    throw "Prewarm script not found: $script"
}

$pime = Join-Path ${env:ProgramFiles(x86)} 'PIME'
$pythonw = Join-Path $pime 'python\python3\pythonw.exe'
if (-not (Test-Path -LiteralPath $pythonw)) {
    $pythonw = Join-Path $Root '.venv\Scripts\pythonw.exe'
}
if (-not (Test-Path -LiteralPath $pythonw)) {
    throw "pythonw.exe not found (PIME or .venv). Install PIME first."
}

$sc = $wsh.CreateShortcut($linkPath)
$sc.TargetPath = $pythonw
$sc.Arguments = '"' + $script + '"'
$sc.WorkingDirectory = $Root
$sc.WindowStyle = 7
$sc.Description = 'Suixie PIME prewarm at logon'
$sc.Save()

$check = $wsh.CreateShortcut($linkPath)
Write-Host "Installed: $linkPath"
Write-Host "  Target: $($check.TargetPath)"
Write-Host "  Args:   $($check.Arguments)"
Write-Host "  WorkDir:$($check.WorkingDirectory)"
