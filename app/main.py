import os
import uuid
import time
import threading
import whisperx
from whisperx.diarize import DiarizationPipeline

from fastapi import FastAPI, UploadFile, File, Form, Request
from fastapi.responses import JSONResponse, HTMLResponse
from fastapi.templating import Jinja2Templates

app = FastAPI()
templates = Jinja2Templates(directory="app/templates")

DEVICE = os.getenv("DEVICE", "cpu")
MODEL_NAME = os.getenv("WHISPER_MODEL", "large-v3")
COMPUTE_TYPE = os.getenv("COMPUTE_TYPE", "int8")
HF_TOKEN = os.getenv("HF_TOKEN")

OUTPUT_MODES = {"text", "timestamps", "speakers"}

print("Cargando modelo WhisperX...")

model = whisperx.load_model(
    MODEL_NAME,
    DEVICE,
    compute_type=COMPUTE_TYPE,
    download_root="/models"
)

tasks: dict = {}
tasks_lock = threading.Lock()


def update_task(task_id: str, status: str, progress: int, message: str, result=None, error=None):
    with tasks_lock:
        t = tasks[task_id]
        t["status"] = status
        t["progress"] = progress
        t["message"] = message
        if result is not None:
            t["result"] = result
        if error is not None:
            t["error"] = error


def process_audio(task_id: str, input_path: str, language: str, output: str, start_time: float):
    try:
        update_task(task_id, "processing", 5, "Cargando audio...")
        audio = whisperx.load_audio(input_path)

        update_task(task_id, "processing", 15, "Transcribiendo...")
        result = model.transcribe(audio, language=language)

        update_task(task_id, "processing", 40, "Alineando...")
        model_a, metadata = whisperx.load_align_model(
            language_code=result["language"],
            device=DEVICE
        )
        result = whisperx.align(
            result["segments"],
            model_a,
            metadata,
            audio,
            DEVICE
        )

        do_diarize = output == "speakers"
        if do_diarize:
            update_task(task_id, "processing", 60, "Inicializando diarización...")
            diarize_model = DiarizationPipeline(
                token=HF_TOKEN,
                device=DEVICE
            )
            update_task(task_id, "processing", 75, "Diarizando...")
            diarize_segments = diarize_model(audio)
            update_task(task_id, "processing", 90, "Asignando hablantes...")
            result = whisperx.assign_word_speakers(
                diarize_segments,
                result
            )

        update_task(task_id, "processing", 95, "Preparando resultado...")
        elapsed = round(time.time() - start_time, 2)
        os.remove(input_path)

        if output == "text":
            full_text = " ".join(s["text"] for s in result["segments"]).strip()
            payload = {
                "language": result.get("language"),
                "text": full_text,
                "elapsed": elapsed
            }
        elif output == "timestamps":
            payload = {
                "language": result.get("language"),
                "segments": [
                    {
                        "start": segment["start"],
                        "end": segment["end"],
                        "text": segment["text"]
                    }
                    for segment in result["segments"]
                ],
                "elapsed": elapsed
            }
        else:
            payload = {
                "language": result.get("language"),
                "segments": [
                    {
                        "speaker": segment.get("speaker", "UNKNOWN"),
                        "start": segment["start"],
                        "end": segment["end"],
                        "text": segment["text"]
                    }
                    for segment in result["segments"]
                ],
                "elapsed": elapsed
            }

        update_task(task_id, "completed", 100, "Completado", result=payload)

    except Exception as e:
        if os.path.exists(input_path):
            os.remove(input_path)
        update_task(task_id, "error", 0, str(e), error=str(e))


@app.get("/", response_class=HTMLResponse)
def root(request: Request):
    return templates.TemplateResponse(
        request,
        "index.html",
        {"model_name": MODEL_NAME, "device": DEVICE},
    )

@app.get("/health")
def health():
    return {
        "status": "ok",
        "model": MODEL_NAME,
        "device": DEVICE
    }


@app.post("/transcribe")
async def transcribe(
    file: UploadFile = File(...),
    language: str = Form("es"),
    output: str | None = Form(None),
    diarize: bool | None = Form(None),
):
    if output is None:
        if diarize is None:
            output = "text"
        else:
            output = "speakers" if diarize else "text"
    if output not in OUTPUT_MODES:
        return JSONResponse(
            content={
                "error": f"output inválido: '{output}'. Usa: text, timestamps o speakers."
            },
            status_code=422,
        )

    task_id = str(uuid.uuid4())
    input_path = f"/audio/{task_id}_{file.filename}"
    start_time = time.time()

    with tasks_lock:
        tasks[task_id] = {
            "status": "queued",
            "progress": 0,
            "message": "En cola",
            "result": None,
            "error": None,
        }

    with open(input_path, "wb") as buffer:
        buffer.write(await file.read())

    thread = threading.Thread(target=process_audio, args=(task_id, input_path, language, output, start_time))
    thread.start()

    return {"task_id": task_id, "status": "queued", "output": output}


@app.get("/status/{task_id}")
def get_status(task_id: str):
    with tasks_lock:
        task = tasks.get(task_id)
    if task is None:
        return JSONResponse(content={"error": "Task not found"}, status_code=404)
    response = {
        "task_id": task_id,
        "status": task["status"],
        "progress": task["progress"],
        "message": task["message"],
    }
    if task["status"] == "completed":
        response["result"] = task["result"]
    if task["status"] == "error":
        response["error"] = task["error"]
    return response
