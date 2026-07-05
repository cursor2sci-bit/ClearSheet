# ClearSheet

Full-stack web app that removes student handwriting from completed worksheets using AI, returning a clean blank copy for revision.

**Stack:** FastAPI (Python) backend + React (Vite + Tailwind CSS) frontend + [Poe OpenAI-compatible API](https://creator.poe.com/docs/external-applications/openai-compatible-api).

## Project structure

```
ClearSheet/
├── backend/
│   ├── app/
│   │   ├── main.py              # FastAPI entry point
│   │   ├── config.py            # Environment settings
│   │   ├── prompts.py           # AI prompt templates
│   │   ├── routers/
│   │   │   └── clean.py         # POST /api/clean
│   │   └── services/
│   │       ├── poe_client.py    # Poe API + image preprocessing
│   │       └── usage.py         # Daily rate limiting
│   ├── requirements.txt
│   └── .env.example
├── frontend/
│   ├── src/
│   │   ├── App.tsx              # Main UI
│   │   ├── components/          # React components
│   │   └── lib/api.ts           # API client + compression
│   ├── package.json
│   └── vite.config.ts           # Dev proxy → backend :8000
└── README.md
```

## Setup

### 1. Backend

```bash
cd backend
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
copy .env.example .env   # Windows — use cp on macOS/Linux
```

Edit `backend/.env`:

```
POE_API_KEY=your_key_from_https://poe.com/api_key
POE_IMAGE_MODEL=GPT-Image-1.5
```

Start the API:

```bash
uvicorn app.main:app --reload --port 8000
```

API docs: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

### 2. Frontend

```bash
cd frontend
npm install
npm run dev
```

Open [http://localhost:5173](http://localhost:5173)

The Vite dev server proxies `/api/*` requests to the backend. Set `VITE_BACKEND_URL` in `frontend/.env` if the API is not on `http://127.0.0.1:8000`.

Copy the example env file:

```bash
copy .env.example .env   # Windows — use cp on macOS/Linux
```

Example `frontend/.env`:

```
VITE_BACKEND_URL=http://127.0.0.1:8000
```

Leave `VITE_BACKEND_URL` empty when the built frontend is served by the backend (same origin).

## Environment variables

| Variable | Default | Description |
|----------|---------|-------------|
| `VITE_BACKEND_URL` | _(empty)_ | Frontend API base URL. Set to `http://127.0.0.1:8000` for local dev on port 5173, or your deployed backend URL |
| `POE_API_KEY` | — | Required. From [poe.com/api_key](https://poe.com/api_key) |
| `POE_IMAGE_MODEL` | `GPT-Image-1.5` | Poe bot name for image editing |
| `FRONTEND_ORIGIN` | `http://localhost:5173` | CORS allowed origin |
| `MAX_UPLOAD_MB` | `15` | Max upload size |
| `DAILY_PAGE_LIMIT` | `50` | Pages per IP per day |

## How it works

1. Student uploads a photo of a completed worksheet
2. Frontend compresses the image (optional server-side enhancement)
3. Backend sends image + prompt to Poe via `POST /v1/chat/completions`
4. Poe image bot returns a cleaned worksheet (Markdown image URL in response)
5. Backend downloads/decodes the result and returns before/after to the UI

## Privacy

Images are sent to Poe's API for processing. Only upload worksheets you have the right to use.
