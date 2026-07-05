@echo off
setlocal
cd /d "%~dp0.."
set "ROOT=%CD%"
set "PATH=%ROOT%\.tools\node;%PATH%"
set "UV=%ROOT%\.tools\uv.exe"

echo === ClearSheet Setup ===
echo.

echo [1/2] Installing frontend dependencies...
cd /d "%ROOT%\frontend"
call npm install
if errorlevel 1 goto :fail

echo [2/2] Installing backend dependencies...
cd /d "%ROOT%\backend"
if exist ".venv" if not exist ".venv\pyvenv.cfg" (
    echo Removing broken .venv ...
    rmdir /s /q ".venv" 2>nul
)
"%UV%" python install 3.12
"%UV%" venv .venv
"%UV%" pip install -r requirements.txt --python ".venv\Scripts\python.exe"
if errorlevel 1 goto :fail

if not exist "%ROOT%\backend\.env" (
    copy "%ROOT%\backend\.env.example" "%ROOT%\backend\.env"
)

echo.
echo === Setup complete ===
echo Add POE_API_KEY to backend\.env, then run scripts\start.bat
goto :end

:fail
echo Setup failed.
pause
exit /b 1

:end
pause
