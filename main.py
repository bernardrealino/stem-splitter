"""Stem Splitter backend: FastAPI + Demucs.

Run:  uvicorn main:app --host 0.0.0.0 --port 8000
"""
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

BASE = Path(__file__).parent
JOBS_DIR = BASE / "data" / "jobs"
JOBS_DIR.mkdir(parents=True, exist_ok=True)

MAX_UPLOAD_MB = 200
JOB_TTL_SECONDS = 60 * 60  # delete finished jobs after 1 hour
ALLOWED_EXT = {".mp3", ".wav", ".flac", ".m4a", ".ogg", ".aac", ".wma", ".opus", ".mp4", ".webm"}

MODELS = {
    "htdemucs": {"label": "Balanced - 4 stems (recommended)", "runs": 1},
    "htdemucs_ft": {"label": "Best quality, ~4x slower - 4 stems", "runs": 4},
    "htdemucs_6s": {"label": "6 stems (adds guitar and piano)", "runs": 1},
}

app = FastAPI(title="Stem Splitter")

jobs: dict[str, dict] = {}
jobs_lock = threading.Lock()
worker_lock = threading.Semaphore(1)  # one separation at a time (CPU/GPU heavy)

PCT_RE = re.compile(rb"(\d{1,3})%\|")


def is_saved(job: dict) -> bool:
    """Songs converted to MIDI are kept as the practice library (no auto-delete)."""
    return job.get("midi", {}).get("status") == "done"


def save_meta(jid: str) -> None:
    with jobs_lock:
        job = jobs.get(jid)
        data = json.dumps(job) if job else None
    if data and (JOBS_DIR / jid).is_dir():
        (JOBS_DIR / jid / "meta.json").write_text(data, encoding="utf-8")


def load_saved_jobs() -> None:
    """Restore finished jobs from disk so the library survives server restarts."""
    for d in JOBS_DIR.iterdir():
        meta = d / "meta.json"
        if not meta.is_file():
            continue
        try:
            job = json.loads(meta.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if job.get("status") != "done":
            continue
        job.setdefault("midi", {"status": "none", "stem": None, "progress": 0.0, "message": ""})
        if job["midi"].get("status") in ("queued", "processing"):
            job["midi"] = {"status": "none", "stem": None, "progress": 0.0, "message": ""}
        jobs[d.name] = job


load_saved_jobs()


def device_name() -> str:
    try:
        import torch

        if torch.cuda.is_available():
            return f"GPU ({torch.cuda.get_device_name(0)})"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "Apple GPU (MPS)"
    except Exception:
        pass
    return "CPU (slow - a 4 min song can take several minutes)"


def cleanup_old_jobs() -> None:
    now = time.time()
    with jobs_lock:
        for jid, job in list(jobs.items()):
            if is_saved(job):
                continue
            if job["status"] in ("done", "error") and now - job["updated"] > JOB_TTL_SECONDS:
                shutil.rmtree(JOBS_DIR / jid, ignore_errors=True)
                jobs.pop(jid, None)
    # also remove orphaned folders from earlier server runs
    for d in JOBS_DIR.iterdir():
        if d.name not in jobs and now - d.stat().st_mtime > JOB_TTL_SECONDS:
            shutil.rmtree(d, ignore_errors=True)


def friendly_error(tail: bytes, code: int) -> str:
    """Reduce a demucs traceback to its last meaningful line, with hints for common causes."""
    text = tail.decode(errors="replace").replace("\r", "\n")
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    last = lines[-1] if lines else f"demucs exited with code {code}"
    low = text.lower()
    if "urlerror" in low or "urlopen" in low or "http error" in low:
        return "Could not download the model weights (first run needs internet access). " + last[:200]
    if "ffmpeg" in low and ("not found" in low or "no such file" in low):
        return "ffmpeg is not installed or not on PATH."
    if "out of memory" in low:
        return "Out of memory. Try a shorter song or the Balanced model."
    return last[:300]


def set_job(jid: str, **fields) -> None:
    with jobs_lock:
        jobs[jid].update(fields, updated=time.time())


def run_job(jid: str, src: Path, model: str, fmt: str, two_stems: str | None) -> None:
    with worker_lock:
        job_dir = JOBS_DIR / jid
        out_dir = job_dir / "out"
        cmd = [sys.executable, "-m", "demucs", "-n", model, "-o", str(out_dir)]
        if fmt == "mp3":
            cmd += ["--mp3", "--mp3-bitrate", "320"]
        if two_stems:
            cmd += ["--two-stems", two_stems]
        cmd.append(str(src))

        set_job(jid, status="processing", progress=0.0, message="Loading model...")
        runs = MODELS[model]["runs"]
        done_runs, last_pct = 0, 0
        tail = b""
        try:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            buf = b""
            while True:
                chunk = os.read(proc.stdout.fileno(), 4096)
                if not chunk:
                    break
                buf = (buf + chunk)[-4096:]
                tail = buf[-1500:]
                m = None
                for m in PCT_RE.finditer(buf):
                    pass
                if m:
                    pct = int(m.group(1))
                    if pct < last_pct - 50:  # tqdm restarted for the next model in the bag
                        done_runs = min(done_runs + 1, runs - 1)
                    last_pct = pct
                    overall = (done_runs + pct / 100) / runs
                    set_job(jid, progress=round(min(overall, 0.99), 3), message="Separating...")
            code = proc.wait()
            if code != 0:
                raise RuntimeError(friendly_error(tail, code))

            track_dir = out_dir / model / src.stem
            files = sorted(track_dir.glob("*.*"))
            if not files:
                raise RuntimeError("No stems were produced")
            stems_dir = job_dir / "stems"
            stems_dir.mkdir(exist_ok=True)
            names = []
            for f in files:
                shutil.move(str(f), stems_dir / f.name)
                names.append(f.name)
            shutil.rmtree(out_dir, ignore_errors=True)
            src.unlink(missing_ok=True)
            set_job(jid, status="done", progress=1.0, message="Done", stems=names)
            save_meta(jid)
        except Exception as e:  # noqa: BLE001
            set_job(jid, status="error", message=str(e))


# ---------- piano transcription (stem -> MIDI) ----------

def set_midi(jid: str, **fields) -> None:
    with jobs_lock:
        job = jobs.get(jid)
        if job is not None:
            job["midi"].update(fields)
            job["updated"] = time.time()


def run_midi(jid: str, stem: str) -> None:
    with worker_lock:
        job_dir = JOBS_DIR / jid
        midi_dir = job_dir / "midi"
        midi_dir.mkdir(exist_ok=True)
        cmd = [sys.executable, str(BASE / "transcribe.py"), str(job_dir / "stems" / stem),
               str(midi_dir / "piano.mid"), str(midi_dir / "piano.json")]
        set_midi(jid, status="processing", progress=0.0, message="Starting...")
        lines: list[str] = []
        try:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    text=True, encoding="utf-8", errors="replace")
            for line in proc.stdout:
                line = line.strip()
                if not line:
                    continue
                lines = (lines + [line])[-30:]
                if line.startswith("PROGRESS "):
                    done, total = map(int, line.split()[1:3])
                    set_midi(jid, progress=round(min(done / max(total, 1), 0.99), 3), message="Transcribing piano...")
                elif line.startswith("STATUS "):
                    set_midi(jid, message=line[7:])
            code = proc.wait()
            if code != 0 or not (midi_dir / "piano.json").exists():
                raise RuntimeError(friendly_error("\n".join(lines).encode(), code))
            count = len(json.loads((midi_dir / "piano.json").read_text(encoding="utf-8"))["notes"])
            set_midi(jid, status="done", progress=1.0, message="Done", notes=count)
        except Exception as e:  # noqa: BLE001
            set_midi(jid, status="error", message=str(e))
        save_meta(jid)


@app.get("/api/config")
def config():
    return {
        "models": [{"id": k, "label": v["label"]} for k, v in MODELS.items()],
        "device": device_name(),
        "max_upload_mb": MAX_UPLOAD_MB,
    }


@app.get("/api/library")
def library():
    with jobs_lock:
        saved = [j for j in jobs.values() if is_saved(j)]
    saved.sort(key=lambda j: j["updated"], reverse=True)
    return [{"id": j["id"], "name": j["name"], "notes": j["midi"].get("notes"), "kind": j.get("kind", "audio"),
             "updated": j["updated"]} for j in saved]


MAX_MIDI_BYTES = 5 * 1024 * 1024


@app.post("/api/import-midi")
async def import_midi(file: UploadFile = File(...)):
    """Practice-only song: a MIDI file, no audio and no AI processing."""
    from midi_import import midi_to_chart

    ext = Path(file.filename or "").suffix.lower()
    if ext not in (".mid", ".midi"):
        raise HTTPException(400, "Please choose a .mid or .midi file")
    data = await file.read(MAX_MIDI_BYTES + 1)
    if len(data) > MAX_MIDI_BYTES:
        raise HTTPException(413, "MIDI file too large (max 5 MB)")

    jid = uuid.uuid4().hex
    midi_dir = JOBS_DIR / jid / "midi"
    midi_dir.mkdir(parents=True)
    (midi_dir / "piano.mid").write_bytes(data)
    try:
        chart = midi_to_chart(str(midi_dir / "piano.mid"))
    except Exception as e:  # noqa: BLE001 - any parse failure means a bad file
        shutil.rmtree(JOBS_DIR / jid, ignore_errors=True)
        msg = str(e) if isinstance(e, ValueError) else "This file could not be read as MIDI"
        raise HTTPException(400, msg)
    (midi_dir / "piano.json").write_text(json.dumps(chart), encoding="utf-8")

    with jobs_lock:
        jobs[jid] = {
            "id": jid,
            "kind": "midi",
            "status": "done",
            "progress": 1.0,
            "message": "Imported",
            "stems": [],
            "midi": {"status": "done", "stem": None, "progress": 1.0, "message": "Imported", "notes": len(chart["notes"])},
            "name": Path(file.filename).stem,
            "updated": time.time(),
        }
    save_meta(jid)
    return {"id": jid}


@app.post("/api/jobs")
async def create_job(
    file: UploadFile = File(...),
    model: str = Form("htdemucs"),
    fmt: str = Form("mp3"),
    two_stems: str = Form(""),
):
    cleanup_old_jobs()
    if model not in MODELS:
        raise HTTPException(400, "Unknown model")
    if fmt not in ("mp3", "wav"):
        raise HTTPException(400, "Format must be mp3 or wav")
    if two_stems and two_stems not in ("vocals", "drums", "bass", "other", "guitar", "piano"):
        raise HTTPException(400, "Invalid two_stems value")
    ext = Path(file.filename or "").suffix.lower()
    if ext not in ALLOWED_EXT:
        raise HTTPException(400, f"Unsupported file type '{ext}'")

    jid = uuid.uuid4().hex
    job_dir = JOBS_DIR / jid
    job_dir.mkdir(parents=True)
    src = job_dir / f"input{ext}"
    size, limit = 0, MAX_UPLOAD_MB * 1024 * 1024
    with src.open("wb") as out:
        while chunk := await file.read(1024 * 1024):
            size += len(chunk)
            if size > limit:
                out.close()
                shutil.rmtree(job_dir, ignore_errors=True)
                raise HTTPException(413, f"File too large (max {MAX_UPLOAD_MB} MB)")
            out.write(chunk)

    with jobs_lock:
        jobs[jid] = {
            "id": jid,
            "status": "queued",
            "progress": 0.0,
            "message": "Waiting in queue...",
            "stems": [],
            "midi": {"status": "none", "stem": None, "progress": 0.0, "message": ""},
            "name": Path(file.filename).stem,
            "updated": time.time(),
        }
    threading.Thread(target=run_job, args=(jid, src, model, fmt, two_stems or None), daemon=True).start()
    return {"id": jid}


def get_job(jid: str) -> dict:
    job = jobs.get(jid)
    if not job:
        raise HTTPException(404, "Job not found (it may have expired)")
    return job


@app.get("/api/jobs/{jid}")
def job_status(jid: str):
    return get_job(jid)


@app.get("/api/jobs/{jid}/stems/{name}")
def get_stem(jid: str, name: str):
    job = get_job(jid)
    if name not in job["stems"]:
        raise HTTPException(404, "Stem not found")
    return FileResponse(JOBS_DIR / jid / "stems" / name, filename=f"{job['name']} - {name}")


@app.get("/api/jobs/{jid}/zip")
def get_zip(jid: str):
    job = get_job(jid)
    if job["status"] != "done":
        raise HTTPException(409, "Job not finished")
    zip_base = JOBS_DIR / jid / "stems_all"
    zip_path = zip_base.with_suffix(".zip")
    if not zip_path.exists():
        shutil.make_archive(str(zip_base), "zip", JOBS_DIR / jid / "stems")
    return FileResponse(zip_path, filename=f"{job['name']} - stems.zip")


@app.post("/api/jobs/{jid}/midi")
def start_midi(jid: str, stem: str = Form(...)):
    job = get_job(jid)
    if job["status"] != "done":
        raise HTTPException(409, "Separate the song first")
    if stem not in job["stems"]:
        raise HTTPException(404, "Stem not found")
    with jobs_lock:
        if job["midi"]["status"] in ("queued", "processing"):
            raise HTTPException(409, "Already transcribing")
        job["midi"] = {"status": "queued", "stem": stem, "progress": 0.0, "message": "Waiting in queue..."}
    threading.Thread(target=run_midi, args=(jid, stem), daemon=True).start()
    return {"ok": True}


@app.get("/api/jobs/{jid}/midi/{kind}")
def get_midi(jid: str, kind: str):
    job = get_job(jid)
    if job["midi"]["status"] != "done":
        raise HTTPException(409, "MIDI not ready")
    if kind == "mid":
        return FileResponse(JOBS_DIR / jid / "midi" / "piano.mid", media_type="audio/midi",
                            filename=f"{job['name']} - piano.mid")
    if kind == "json":
        return FileResponse(JOBS_DIR / jid / "midi" / "piano.json", media_type="application/json")
    raise HTTPException(404, "Unknown format")


@app.delete("/api/jobs/{jid}")
def delete_job(jid: str):
    get_job(jid)
    with jobs_lock:
        jobs.pop(jid, None)
    shutil.rmtree(JOBS_DIR / jid, ignore_errors=True)
    return {"ok": True}


app.mount("/", StaticFiles(directory=BASE / "static", html=True), name="static")
