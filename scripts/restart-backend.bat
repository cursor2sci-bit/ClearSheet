@echo off
setlocal EnableDelayedExpansion
cd /d "%~dp0.."
set "ROOT=%CD%"
set "UV=%ROOT%\.tools\uv.exe"

echo Stopping anything on port 8000...

powershell -NoProfile -Command "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" -ErrorAction SilentlyContinue | Where-Object { $_.CommandLine -match 'uvicorn|app\.main:app|multiprocessing\.spawn' } | ForEach-Object { Write-Host ('  stop python PID ' + $_.ProcessId); Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }; Get-NetTCPConnection -LocalPort 8000 -ErrorAction SilentlyContinue | ForEach-Object { Write-Host ('  stop port 8000 PID ' + $_.OwningProcess); Stop-Process -Id $_.OwningProcess -Force -ErrorAction SilentlyContinue }"

:kill8000
set "FOUND=0"
for /f "tokens=5" %%a in ('netstat -ano ^| findstr ":8000" ^| findstr /V "TIME_WAIT"') do (
    set "FOUND=1"
    echo   taskkill PID %%a
    taskkill /F /PID %%a >nul 2>&1
)
if "!FOUND!"=="1" (
    timeout /t 2 /nobreak >nul
    goto kill8000
)

echo Starting backend with detection fix tune-v33...

set "BACKEND_VENV="

if exist "%ROOT%\backend\.venv\pyvenv.cfg" (
    set "BACKEND_VENV=%ROOT%\backend\.venv\Scripts\uvicorn.exe"
    goto :launch_backend
)

if exist "%ROOT%\backend\.venv-fixed\Scripts\uvicorn.exe" (
    set "BACKEND_VENV=%ROOT%\backend\.venv-fixed\Scripts\uvicorn.exe"
    echo   Using repaired env: backend\.venv-fixed
    goto :launch_backend
)

echo ERROR: Broken venv. Run scripts\repair-backend.bat first.
pause
exit /b 1

:launch_backend
if not exist "!BACKEND_VENV!" (
    echo ERROR: Run scripts\setup.bat or scripts\repair-backend.bat first.
    pause
    exit /b 1
)

start "ClearSheet Backend" cmd /k "cd /d %ROOT%\backend && "!BACKEND_VENV!" app.main:app --host 0.0.0.0 --port 8000"

echo Waiting for health check...
powershell -NoProfile -Command "$ok=$false; for($i=0;$i -lt 20;$i++){ try { $h=Invoke-RestMethod -Uri 'http://127.0.0.1:8000/api/health' -TimeoutSec 3; if($h.detect_tune_version -eq 'tune-v33'){ Write-Host ('OK detect_tune_version=' + $h.detect_tune_version); if($h.lan_app_url){ Write-Host ('Mobile (same Wi-Fi): ' + $h.lan_app_url) }; $ok=$true; break } elseif($h.detect_tune_version){ Write-Host ('WRONG VERSION: ' + $h.detect_tune_version + ' — close backend and run again'); break } } catch {}; Start-Sleep -Seconds 1 }; if(-not $ok){ Write-Host 'FAILED: Backend not responding or wrong tune version. Close ALL ClearSheet Backend windows, then run this script again.'; exit 1 }"

if errorlevel 1 pause
exit /b 0
