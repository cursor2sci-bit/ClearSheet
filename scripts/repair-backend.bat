@echo off
setlocal
cd /d "%~dp0.."
set "ROOT=%CD%"
set "UV=%ROOT%\.tools\uv.exe"

echo === ClearSheet backend repair ===
echo.
echo Close ALL "ClearSheet Backend" terminal windows first, then press any key...
pause >nul

echo Stopping port 8000...
powershell -NoProfile -Command "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" -ErrorAction SilentlyContinue | Where-Object { $_.CommandLine -match 'uvicorn|app\.main:app|multiprocessing\.spawn' } | ForEach-Object { Write-Host ('  stop python PID ' + $_.ProcessId); Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }; Get-NetTCPConnection -LocalPort 8000 -State Listen -ErrorAction SilentlyContinue | ForEach-Object { Write-Host ('  stop listener PID ' + $_.OwningProcess); Stop-Process -Id $_.OwningProcess -Force -ErrorAction SilentlyContinue }"
timeout /t 2 /nobreak >nul

cd /d "%ROOT%\backend"

if exist ".venv" (
    echo Removing broken .venv ...
    rmdir /s /q ".venv" 2>nul
)

if not exist "%UV%" (
    echo ERROR: Missing %UV%
    pause
    exit /b 1
)

echo Creating fresh virtual environment...
"%UV%" venv .venv
if errorlevel 1 goto :fail

echo Installing Python packages...
"%UV%" pip install -r requirements.txt --python ".venv\Scripts\python.exe"
if errorlevel 1 goto :fail

echo.
echo Repair complete. Run scripts\start.bat or scripts\restart-backend.bat
goto :end

:fail
echo Repair failed.
pause
exit /b 1

:end
pause
