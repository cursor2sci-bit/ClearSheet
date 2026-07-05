@echo off

setlocal EnableDelayedExpansion

cd /d "%~dp0.."

set "ROOT=%CD%"

set "PATH=%ROOT%\.tools\node;%PATH%"

set "UV=%ROOT%\.tools\uv.exe"



if not exist "%ROOT%\frontend\node_modules" (

    echo Running first-time setup...

    call "%ROOT%\scripts\setup.bat"

)



echo Checking port 8000...

powershell -NoProfile -Command "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" -ErrorAction SilentlyContinue | Where-Object { $_.CommandLine -match 'uvicorn|app\.main:app|multiprocessing\.spawn' } | ForEach-Object { Write-Host ('Stopping python PID ' + $_.ProcessId); Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }; Get-NetTCPConnection -LocalPort 8000 -ErrorAction SilentlyContinue | ForEach-Object { Write-Host ('Stopping port 8000 PID ' + $_.OwningProcess); Stop-Process -Id $_.OwningProcess -Force -ErrorAction SilentlyContinue }"

:kill8000

set "FOUND=0"

for /f "tokens=5" %%a in ('netstat -ano ^| findstr ":8000" ^| findstr /V "TIME_WAIT"') do (

    set "FOUND=1"

    echo Stopping stuck process on port 8000 ^(PID %%a^)...

    taskkill /F /PID %%a >nul 2>&1

)

if "!FOUND!"=="1" (

    timeout /t 2 /nobreak >nul

    goto kill8000

)

echo Checking port 5173...

for /f "tokens=5" %%a in ('netstat -ano ^| findstr ":5173.*LISTENING"') do (

    echo Stopping stuck process on port 5173 ^(PID %%a^)...

    taskkill /F /PID %%a >nul 2>&1

)

timeout /t 1 /nobreak >nul



echo Starting ClearSheet backend...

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

if exist "%UV%" (

    start "ClearSheet Backend" cmd /k "cd /d %ROOT%\backend && %UV% run uvicorn app.main:app --host 0.0.0.0 --port 8000"

    goto :backend_started

)

echo ERROR: Backend venv broken. Run scripts\repair-backend.bat first.

pause

exit /b 1



:launch_backend

if not exist "!BACKEND_VENV!" (

    echo ERROR: Backend not set up. Run scripts\setup.bat or scripts\repair-backend.bat first.

    pause

    exit /b 1

)

start "ClearSheet Backend" cmd /k "cd /d %ROOT%\backend && "!BACKEND_VENV!" app.main:app --host 0.0.0.0 --port 8000"



:backend_started



timeout /t 4 /nobreak >nul

echo Verifying backend detection version tune-v33...

powershell -NoProfile -Command "$ok=$false; $lan=''; for($i=0;$i -lt 20;$i++){ try { $h=Invoke-RestMethod -Uri 'http://127.0.0.1:8000/api/health' -TimeoutSec 3; if($h.detect_tune_version -eq 'tune-v33'){ Write-Host ('  OK detect_tune_version=' + $h.detect_tune_version); if($h.lan_app_url){ Write-Host ('  Mobile (same Wi-Fi): ' + $h.lan_app_url); $lan=$h.lan_app_url }; $ok=$true; break } elseif($h.detect_tune_version){ Write-Host ('  WRONG VERSION: ' + $h.detect_tune_version + ' — close ALL ClearSheet Backend windows and run start.bat again'); break } } catch {}; Start-Sleep -Seconds 1 }; if(-not $ok){ Write-Host '  ERROR: Backend not responding or wrong tune version on http://127.0.0.1:8000'; exit 1 }"

if errorlevel 1 pause



timeout /t 1 /nobreak >nul



echo Building frontend for http://127.0.0.1:8000 ...

cd /d "%ROOT%\frontend"

call npm run build

if errorlevel 1 (

    echo WARNING: Frontend build failed — :8000 may show an old UI. Dev UI: http://localhost:5173

)



timeout /t 1 /nobreak >nul



echo Starting ClearSheet frontend...

start "ClearSheet Frontend" cmd /k "cd /d %ROOT%\frontend && npm run dev"



timeout /t 3 /nobreak >nul



echo Opening ClearSheet in your browser...

echo   Primary: http://127.0.0.1:8000

echo   Dev UI:    http://localhost:5173

start "" "http://127.0.0.1:8000"



echo.

echo ClearSheet is running!

echo   Website:  http://127.0.0.1:8000
echo   Mobile:   same Wi-Fi — see URL above or on the upload screen
echo   Firewall: run scripts\allow-lan-firewall.bat once if phone cannot connect
echo   Quick link: Open ClearSheet.url (double-click in project folder)
echo   Dev UI:   http://localhost:5173

echo.

echo Keep both terminal windows open while using the app.

echo.

pause
