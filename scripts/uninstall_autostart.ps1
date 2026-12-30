# ==============================================================================
# ADAM - Windows Autostart Uninstall Script
# Removes ADAM from Windows startup and stops any running background daemon.
# ==============================================================================

Write-Host "==============================================================" -ForegroundColor Cyan
Write-Host "       ADAM Autostart Removal & Daemon Shutdown" -ForegroundColor Cyan
Write-Host "==============================================================" -ForegroundColor Cyan

$projectDir = Split-Path -Parent $PSScriptRoot
$venvPython = Join-Path $projectDir ".venv\Scripts\python.exe"

# 1. Stop background daemon
Write-Host "[1/2] Stopping running ADAM daemon..." -ForegroundColor Yellow
if (Test-Path $venvPython) {
    try {
        & $venvPython (Join-Path $projectDir "adam_ctl.py") quit
    } catch {
        Write-Host "  -> Daemon was not responding to IPC."
    }
}

# Ensure all pythonw processes running adam_daemon.py are terminated
Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -like "*adam_daemon.py*" } | ForEach-Object {
    Write-Host "  -> Terminating PID $($_.ProcessId)"
    Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue
}

# 2. Remove Startup Shortcut
Write-Host "[2/2] Removing startup launcher from Windows Startup..." -ForegroundColor Yellow
$startupFolder = [System.Environment]::GetFolderPath('Startup')
$vbsPath = Join-Path $startupFolder "ADAM_Assistant.vbs"

if (Test-Path $vbsPath) {
    Remove-Item $vbsPath -Force
    Write-Host "  -> Removed: $vbsPath" -ForegroundColor Green
} else {
    Write-Host "  -> Autostart launcher was not found in Startup folder." -ForegroundColor Gray
}

Write-Host "`n==============================================================" -ForegroundColor Green
Write-Host " SUCCESS: ADAM autostart has been completely uninstalled." -ForegroundColor Green
Write-Host "==============================================================" -ForegroundColor Green
