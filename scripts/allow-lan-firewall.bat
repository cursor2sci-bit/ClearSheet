@echo off
setlocal
cd /d "%~dp0.."
echo Allowing ClearSheet on port 8000 through Windows Firewall (LAN / mobile access)...
echo Requires Administrator — approve the UAC prompt if shown.
echo.
netsh advfirewall firewall delete rule name="ClearSheet LAN 8000" >nul 2>&1
netsh advfirewall firewall add rule name="ClearSheet LAN 8000" dir=in action=allow protocol=TCP localport=8000
if errorlevel 1 (
    echo FAILED. Right-click this file and choose "Run as administrator".
    pause
    exit /b 1
)
echo.
echo Done. Mobile devices on the same Wi-Fi can connect to port 8000.
pause
