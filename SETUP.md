# ClearSheet — Quick Start

Everything is set up with **portable runtimes** inside `.tools/` — you do **not** need to install Node.js or Python system-wide.

## Run the app (every time)

Double-click:

```
scripts\start.bat
```

Then open [http://localhost:5173](http://localhost:5173)

## First-time / reinstall dependencies

```
scripts\setup.bat
```

## Add your OpenRouter API key (optional — for Deep clean AI pass)

OpenCV cleaning works **without** any API key. To enable the optional AI table pass in **Deep** mode:

Open `backend\.env` and set:

```
OPENROUTER_API_KEY=your_key_here
AI_ENABLED=true
```

Get a key at [openrouter.ai/keys](https://openrouter.ai/keys), then restart the backend (close the backend window and run `scripts\start.bat` again).

Recommended models for Hong Kong (already set in `.env.example`):

```
AI_MODEL=bytedance-seed/seedream-4.5
AI_IMAGE_FALLBACK_MODEL=black-forest-labs/flux.2-pro
```

These avoid Google Gemini and OpenAI, which are often blocked or restricted in HK.

## Manual start (optional)

```bat
REM Backend
cd backend
..\.tools\uv.exe run uvicorn app.main:app --reload --port 8000

REM Frontend (new terminal)
set PATH=%CD%\.tools\node;%PATH%
cd frontend
npm run dev
```

## Status check

- Frontend: [http://localhost:5173](http://localhost:5173)
- Backend health: [http://127.0.0.1:8000/api/health](http://127.0.0.1:8000/api/health)
- API docs: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
