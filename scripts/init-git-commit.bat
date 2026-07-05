@echo off
setlocal
cd /d "%~dp0.."
set "GIT=%LOCALAPPDATA%\GitHubDesktop\app-3.6.1\resources\app\git\cmd\git.exe"
if not exist "%GIT%" (
    for /d %%D in ("%LOCALAPPDATA%\GitHubDesktop\app-*") do set "GIT=%%D\resources\app\git\cmd\git.exe"
)
"%GIT%" reset
"%GIT%" add -A
"%GIT%" -c user.name=ClearSheet -c user.email=clearsheet@users.noreply.github.com commit -m "Initial commit: ClearSheet handwriting removal app"
"%GIT%" log -1 --oneline
"%GIT%" status --short
