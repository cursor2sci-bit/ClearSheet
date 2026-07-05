@echo off
setlocal EnableDelayedExpansion
cd /d "%~dp0.."
set "ROOT=%CD%"

rem Git bundled with GitHub Desktop (adjust version folder if GitHub Desktop updates)
set "GIT=C:\Users\harie\AppData\Local\GitHubDesktop\app-3.6.1\resources\app\git\cmd\git.exe"
if not exist "%GIT%" (
    for /d %%D in ("%LOCALAPPDATA%\GitHubDesktop\app-*") do set "GIT=%%D\resources\app\git\cmd\git.exe"
)
if not exist "%GIT%" (
    echo Git not found. Install GitHub Desktop or Git for Windows, then run this script again.
    pause
    exit /b 1
)

echo Preparing ClearSheet for GitHub...
echo   Project: %ROOT%
echo.

if not exist "%ROOT%\.git" (
    echo Initializing git repository...
    "%GIT%" -C "%ROOT%" init
    "%GIT%" -C "%ROOT%" branch -M main
)

echo Staging files (secrets and large folders are excluded by .gitignore)...
"%GIT%" -C "%ROOT%" add -A
"%GIT%" -C "%ROOT%" status --short

echo.
set "HAS_CHANGES="
for /f %%a in ('"%GIT%" -C "%ROOT%" status --porcelain') do set "HAS_CHANGES=1"

if defined HAS_CHANGES (
    "%GIT%" -C "%ROOT%" -c user.name="ClearSheet" -c user.email="clearsheet@users.noreply.github.com" commit -m "Initial commit: ClearSheet handwriting removal app"
    if errorlevel 1 (
        echo Commit failed.
        pause
        exit /b 1
    )
    echo.
    echo Committed successfully.
) else (
    echo Nothing new to commit — repository is already up to date.
)

echo.
echo Opening GitHub Desktop...
start "" "%LOCALAPPDATA%\GitHubDesktop\GitHubDesktop.exe"

echo.
echo In GitHub Desktop:
echo   1. File -^> Add local repository
echo   2. Choose this folder: %ROOT%
echo   3. Click "Publish repository" (top bar)
echo   4. Name: clearsheet  (or any name you like)
echo   5. Uncheck "Keep this code private" if you want it public
echo   6. Click Publish repository
echo.
pause
