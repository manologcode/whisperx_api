# AGENTS.md — whisperx_api

## Stack

- **FastAPI** single-file app at `app/main.py` (entrypoint: `app.main:app`)
- **WhisperX** for transcription + alignment + diarization
- **GPU required** — NVIDIA + Container Toolkit, RTX 3070 8 GB
- **Starlette 1.0.0+** — `TemplateResponse` signature is `templates.TemplateResponse(request, "name")`, NOT the old `(name, {request})`.

## Configuration

Env vars via `.env` file (see `.env-sample`):

| Variable | Default | Notes |
|---|---|---|
| `HF_TOKEN` | — | Required for diarization (pyannote/speaker-diarization-3.1) |
| `WHISPER_MODEL` | `large-v3` | VRAM: `medium` ~2.5 GB, `large-v3` ~5 GB |
| `DEVICE` | `cpu` | `cuda` or `cpu` |
| `COMPUTE_TYPE` | `int8` | `int8`/`float16`/`float32` |

## Async processing

- `POST /transcribe` returns `{"task_id": "..."}` immediately → processing runs in a **`threading.Thread`** (not an async queue)
- `GET /status/{task_id}` polls progress: state machine `queued` → `processing` → `completed` | `error`
- Results held in-memory in a global `dict` with a `threading.Lock` — lost on restart

## Docker

```bash
# Build + run
docker compose up -d --build
```

## Deploy to server

```bash
rsync -avz --exclude={'audio/','models/','__pycache__/','.git/','.env'} \
  ./ manolog@192.168.1.69:~/services/whisperx_api
scp .env manolog@192.168.1.69:~/services/whisperx_api/.env
ssh manolog@192.168.1.69 "cd ~/services/whisperx_api && docker compose up -d --build"
```

## Gotchas

- **Don't hardcode env vars in `docker-compose.yml`** — use `env_file: .env`
- **Old containers hold GPU memory** — `docker rm -f` a dead container may not kill its Python process; check `nvidia-smi` and kill leftovers via `docker run --rm --pid=host alpine kill -9 <PID>`
- **Model loads at import time** (top-level) — server blocks on startup until model is in memory
- **No test suite** — run manually via curl
- **Audio files** go to `/audio`, models to `/models`, HF cache to `/root/.cache/huggingface` (all Docker volumes)
- **No auth, no rate limiting** — private LAN service

## Endpoints

| Path | Method | Notes |
|---|---|---|
| `/` | GET | HTML frontend (Jinja2) |
| `/health` | GET | JSON healthcheck |
| `/docs` | GET | Swagger UI |
| `/transcribe` | POST | Multipart: `file`, `language` (default `es`), `output` (default `text`; `text`/`timestamps`/`speakers`) |
| `/status/{task_id}` | GET | Poll progress |
