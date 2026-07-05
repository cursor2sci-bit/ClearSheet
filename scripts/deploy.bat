@echo off
setlocal
cd /d "%~dp0.."
set "ROOT=%CD%"
set "PATH=%ROOT%\.tools\node;%PATH%"

echo Building frontend...
cd /d "%ROOT%\frontend"
call npm run build
if errorlevel 1 exit /b 1

echo.
echo Frontend built to frontend\dist
echo.
echo Production options:
echo   1. Docker:  docker compose up --build
echo   2. Render:  connect repo and use render.yaml
echo   3. Local:   cd backend ^&^& uv run uvicorn app.main:app --host 0.0.0.0 --port 8000
echo.
echo Set VITE_BACKEND_URL to your backend URL before building for separate frontend hosting.
echo Set FRONTEND_ORIGIN and FRONTEND_URL in backend/.env for CORS.
pause
