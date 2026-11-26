# transcriptor-local

API REST con WhisperX para transcripción + diarización de audio vía Docker.

## Requisitos

- Docker + Docker Compose
- GPU NVIDIA + [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)
- Token de HuggingFace con [pyannote/speaker-diarization-3.1](https://huggingface.co/pyannote/speaker-diarization-3.1) aceptado

## Configuración

Copia `.env-sample` a `.env` y ajusta los valores:

```bash
cp .env-sample .env
```

| Variable        | Default     | Descripción |
|-----------------|-------------|-------------|
| `HF_TOKEN`      | —           | Token de HuggingFace (obligatorio para diarización) |
| `WHISPER_MODEL` | `large-v3`  | Modelo Whisper (`tiny`, `base`, `small`, `medium`, `large-v3`) |
| `DEVICE`        | `cpu`       | `cpu` o `cuda` |
| `COMPUTE_TYPE`  | `int8`      | Precisión (`int8`, `float16`, `float32`) |

## Uso

### Opción 1: Desde repositorio

```bash
docker compose up -d --build
```

### Opción 2: Desde imagen publicada (sin clonar)

Crea un archivo `docker-compose.yml`:

```yaml
services:
  whisperx-api:
    image: manologcode/whisperx_api:latest
    container_name: whisperx-api
    
    ports:
      - "6999:6999"  # Cambia el primer número para otro puerto (ej: "8000:6999")
    
    volumes:
      - ./audio:/audio
      - ./models:/models
      - ./huggingface_cache:/root/.cache/huggingface
    
    env_file: .env
    
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: all
              capabilities: [gpu]
    
    restart: unless-stopped
```

**Para usar otro puerto**, cambia la línea `ports`:

```yaml
ports:
  - "8000:6999"  # Accesible en http://localhost:8000
  # "Puerto_local:Puerto_contenedor"
```

Luego crea `.env`:

```bash
cp .env-sample .env  # o crea manualmente con tus valores
```

Y ejecuta:

```bash
docker compose up -d
```

### Healthcheck

```bash
curl http://localhost:6999/
```

### Transcribir (asíncrono)

```bash
# Iniciar tarea
curl -X POST http://localhost:6999/transcribe \
  -F "file=@audio.mp3"
# → {"task_id": "abc-123", "status": "queued"}

# Consultar progreso
curl http://localhost:6999/status/abc-123
# → {"task_id": "abc-123", "status": "processing", "progress": 40, "message": "Transcribiendo..."}

# Cuando finaliza (status: "completed") el resultado viene en "result"
```

```bash
# Texto plano (por defecto, sin marcas de tiempo)
curl -X POST http://localhost:6999/transcribe \
  -F "file=@audio.mp3" -F "output=text"

# Marcas de tiempo + texto (sin diarización)
curl -X POST http://localhost:6999/transcribe \
  -F "file=@audio.mp3" -F "output=timestamps"

# Hablante + marcas de tiempo + texto (diarización)
curl -X POST http://localhost:6999/transcribe \
  -F "file=@audio.mp3" -F "output=speakers"

# Idioma específico (default: es)
curl -X POST http://localhost:6999/transcribe \
  -F "file=@audio.mp3" -F "language=en"
```

## Endpoints

### `POST /transcribe`

| Parámetro  | Default | Descripción |
|------------|---------|-------------|
| `file`     | —       | Archivo de audio (mp3, wav, m4a, etc.) |
| `language` | `"es"`  | Código ISO del idioma |
| `output`   | `"text"`| Formato de resultado: `text`, `timestamps` o `speakers` |
| `diarize`  | —       | Alias antiguo: `true` → `speakers`, `false` → `text` |

Devuelve un `task_id` para consultar el progreso.

Formatos de `result`:

```jsonc
// output=text
{ "language": "es", "text": "...", "elapsed": 12.3 }

// output=timestamps
{ "language": "es", "segments": [
  { "start": 0.0, "end": 2.5, "text": "..." }
], "elapsed": 12.3 }

// output=speakers
{ "language": "es", "segments": [
  { "speaker": "SPEAKER_00", "start": 0.0, "end": 2.5, "text": "..." }
], "elapsed": 12.3 }
```

### `GET /status/{task_id}`

| Campo      | Descripción |
|------------|-------------|
| `status`   | `queued` / `processing` / `completed` / `error` |
| `progress` | Porcentaje estimado (0–100) |
| `message`  | Etapa actual del proceso |
| `result`   | Resultado final (solo si `completed`) |
| `error`    | Mensaje de error (solo si `error`) |

## Despliegue

```bash
rsync -avz --exclude={'audio/','models/','__pycache__/','.git/','.env'} \
  ./ manolog@192.168.1.69:~/services/whisperx_api

ssh manolog@192.168.1.69
cd ~/services/whisperx_api && docker compose up -d --build
```

Swagger: `http://localhost:6999/docs`
