import os, uuid, glob, shutil, traceback
from typing import Optional
from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from ultralytics import YOLO
import torch

# --------- paths ---------
MEDIA_DIR = "media"
WEIGHTS = os.environ.get("YOLO_WEIGHTS", "weights/best.pt")
os.makedirs(MEDIA_DIR, exist_ok=True)
os.makedirs("weights", exist_ok=True)

# --------- device pick ---------
if torch.backends.mps.is_available():
    DEVICE = "mps"
elif torch.cuda.is_available():
    DEVICE = 0
else:
    DEVICE = "cpu"

# --------- model (fallback to yolov8s-seg) ---------
if not os.path.exists(WEIGHTS):
    print(f"[WARN] Weights '{WEIGHTS}' not found. Falling back to 'yolov8s-seg.pt' (will auto-download).")
    WEIGHTS = "yolov8s-seg.pt"

print(f"[INFO] Loading model {WEIGHTS} on {DEVICE}")
model = YOLO(WEIGHTS)

# --------- app ---------
app = FastAPI(title="Ringneck Segmentation Backend")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # dev: allow your phone/laptop
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/media", StaticFiles(directory=MEDIA_DIR), name="media")

# --------- helpers ---------
def write_upload_to(path: str, up: UploadFile):
    with open(path, "wb") as f:
        while True:
            chunk = up.file.read(1024 * 1024)
            if not chunk:
                break
            f.write(chunk)

def find_output_video(pred_dir: str) -> Optional[str]:
    for ext in ("*.mp4", "*.mov", "*.avi", "*.mkv", "*.webm", "*.m4v", "*.gif"):
        files = glob.glob(os.path.join(pred_dir, ext))
        if files:
            return files[0]
    return None

# --------- routes ---------
@app.get("/health")
def health():
    return {
        "ok": True,
        "device": str(DEVICE),
        "weights": WEIGHTS,
        "ffmpeg": bool(shutil.which("ffmpeg")),
    }

@app.post("/segment_file")
def segment_file(file: UploadFile = File(...)):
    """
    Receives a video file, runs YOLO segmentation+tracking, returns annotated video URL.
    """
    try:
        if not shutil.which("ffmpeg"):
            return {"ok": False, "error": "FFmpeg not installed on server."}

        # new job dir
        job_id = str(uuid.uuid4())
        job_dir = os.path.join(MEDIA_DIR, job_id)
        os.makedirs(job_dir, exist_ok=True)

        # save upload
        orig_name = file.filename or "upload.mp4"
        _, ext = os.path.splitext(orig_name)
        ext = ext or ".mp4"
        src_path = os.path.join(job_dir, f"input{ext}")
        write_upload_to(src_path, file)

        # run segmentation + tracking (per-bird IDs via tracker)
        model.track(
            source=src_path,
            save=True,
            project=job_dir,
            name="pred",
            tracker="bytetrack.yaml",   # or "botsort.yaml"
            persist=True,
            conf=0.3,
            iou=0.5,
            imgsz=640,
            device=DEVICE,
            vid_stride=1,
        )

        # locate annotated output
        pred_dir = os.path.join(job_dir, "pred")
        out_video = find_output_video(pred_dir)
        if not out_video:
            return {"ok": False, "error": "No output video produced."}

        rel = os.path.relpath(out_video, MEDIA_DIR).replace("\\", "/")
        host = os.environ.get("BACKEND_PUBLIC", "http://192.168.70.80:8000")
        return {
            "ok": True,
            "result_url": f"/media/{rel}",
            "result_url_full": f"{host}/media/{rel}",
            "device": str(DEVICE),
            "weights": WEIGHTS,
        }
    except Exception as e:
        traceback.print_exc()
        return {"ok": False, "error": str(e)}
