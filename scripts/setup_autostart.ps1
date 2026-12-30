# ==============================================================================
# ADAM - One-Time Windows Autostart Setup Script
# Configures ADAM to start silently in the background when you sign in to Windows.
# Requires NO administrator privileges. Runs under your normal user account.
# ==============================================================================

$ErrorActionPreference = "Stop"

Write-Host "==============================================================" -ForegroundColor Cyan
Write-Host "       ADAM Hands-Free Windows Autostart Setup" -ForegroundColor Cyan
Write-Host "==============================================================" -ForegroundColor Cyan

$projectDir = Split-Path -Parent $PSScriptRoot
$venvPythonw = Join-Path $projectDir ".venv\Scripts\pythonw.exe"
$venvPython  = Join-Path $projectDir ".venv\Scripts\python.exe"
$daemonScript = Join-Path $projectDir "adam_daemon.py"

# 1. Verify Virtual Environment and Scripts
if (-not (Test-Path $venvPythonw)) {
    Write-Error "Virtual environment pythonw.exe not found at $venvPythonw. Please ensure requirements are installed."
    exit 1
}

if (-not (Test-Path $daemonScript)) {
    Write-Error "Daemon entry point not found at $daemonScript."
    exit 1
}

# 2. Configure Windows Startup Folder Launcher
$startupFolder = [System.Environment]::GetFolderPath('Startup')
$vbsPath = Join-Path $startupFolder "ADAM_Assistant.vbs"

Write-Host "[1/4] Installing silent autostart runner in Windows Startup..." -ForegroundColor Yellow
$vbsContent = @"
Set WshShell = CreateObject("WScript.Shell")
WshShell.CurrentDirectory = "$projectDir"
WshShell.Run """$venvPythonw"" ""$daemonScript""", 0, False
"@

Set-Content -Path $vbsPath -Value $vbsContent -Encoding ASCII
Write-Host "  -> Installed: $vbsPath" -ForegroundColor Green

# 3. Stop any existing running instance
Write-Host "[2/4] Stopping any previous instance..." -ForegroundColor Yellow
try {
    & $venvPython (Join-Path $projectDir "adam_ctl.py") quit 2>&1 | Out-Null
} catch {}
Start-Sleep -Milliseconds 800

# 4. Launch ADAM Background Daemon Now
Write-Host "[3/4] Launching ADAM background daemon (silent)..." -ForegroundColor Yellow
Start-Process "wscript.exe" -ArgumentList "`"$vbsPath`""
Start-Sleep -Seconds 3

# 5. Verify Running Status
Write-Host "[4/4] Verifying daemon status..." -ForegroundColor Yellow
& $venvPython (Join-Path $projectDir "adam_ctl.py") status

Write-Host "`n==============================================================" -ForegroundColor Green
Write-Host " SUCCESS: ADAM is configured and running in the background." -ForegroundColor Green
Write-Host " - ADAM will start automatically every time you sign in to Windows." -ForegroundColor Green
Write-Host " - No browser, terminal, or push-to-talk button is required." -ForegroundColor Green
Write-Host " - To wake Adam: Say 'Adam' (or 'Hey Adam') -> Hear 'Yes, sir?' -> Speak your request, or say 'Adam, open Notepad' in one breath." -ForegroundColor Green
Write-Host " - To sleep Adam: Say 'Adam, go to sleep'." -ForegroundColor Green
Write-Host " - To control Adam: .venv\Scripts\python.exe adam_ctl.py [status|probe|diag|ask|mute|quit]" -ForegroundColor Green
Write-Host "==============================================================" -ForegroundColor Green
