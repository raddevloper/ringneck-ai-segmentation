# app_streamlit.py
import os, shutil, tempfile, subprocess
from pathlib import Path
import streamlit as st
from ultralytics import YOLO
import torch

# =========================
# Config & constants
# =========================
st.set_page_config(page_title="Ringneck Segmentation", page_icon="🦜", layout="wide")

ROOT = Path(__file__).resolve().parent
MEDIA_DIR = ROOT / "media"
MEDIA_DIR.mkdir(parents=True, exist_ok=True)
(Path(ROOT / "weights")).mkdir(exist_ok=True)

WEIGHTS = os.environ.get("YOLO_WEIGHTS", "weights/best.pt")
DEFAULT_DISPLAY_W = 720  # قاب ثابت برای UI

# =========================
# Styling (CSS)
# =========================
CSS = f"""
<style>
.main .block-container {{ max-width: 1100px; }}
.card {{
  background: #fff; border-radius: 18px; padding: 18px;
  box-shadow: 0 10px 28px rgba(0,0,0,.08);
}}
.stButton>button {{ border-radius: 12px; padding: .6rem 1rem; }}
.logo {{ height: 60px; border-radius: 12px; }}
.caption {{ opacity:.75; font-size:.95rem; }}
.video-wrap {{ max-width:{DEFAULT_DISPLAY_W}px; margin: 0 auto;
  border-radius:16px; overflow:hidden; box-shadow:0 8px 24px rgba(0,0,0,.08); }}
pre {{ white-space: pre-wrap; }}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

# =========================
# Device & model
# =========================
def pick_device():
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return 0
    return "cpu"

DEVICE = pick_device()

@st.cache_resource(show_spinner=False)
def load_model():
    w = WEIGHTS
    if not Path(w).exists():
        st.warning(f"Custom weights '{w}' not found. Falling back to 'yolov8s-seg.pt' (auto-download on first run).")
        w = "yolov8s-seg.pt"
    st.info(f"Loading model: {w} on device: {DEVICE}")
    return YOLO(w)

def ensure_ffmpeg() -> bool:
    return shutil.which("ffmpeg") is not None

def transcode_scale(in_path: Path, target_w: int) -> Path:
    """
    نسخه‌ی سبک برای نمایش UI می‌سازد (عرض ثابت، نسبت حفظ می‌شود).
    فایل اصلی دست‌نخورده می‌ماند.
    """
    if not ensure_ffmpeg():
        return in_path
    out = Path(tempfile.mkstemp(suffix=".mp4")[1])
    cmd = [
        "ffmpeg", "-y", "-i", str(in_path),
        "-vf", f"scale={target_w}:-2",  # keep aspect
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "22",
        "-c:a", "aac", "-b:a", "128k",
        "-movflags", "+faststart",
        str(out),
    ]
    subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    return out if out.exists() else in_path

def to_mp4_if_needed(path: Path) -> Path:
    if path.suffix.lower() == ".mp4" or not ensure_ffmpeg():
        return path
    out = path.with_suffix(".mp4")
    cmd = ["ffmpeg","-y","-i",str(path),"-c:v","libx264","-pix_fmt","yuv420p","-c:a","aac","-b:a","128k",
           "-movflags","+faststart",str(out)]
    subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    return out if out.exists() else path

def find_first_video(d: Path) -> Path | None:
    exts = (".mp4",".mov",".m4v",".avi",".mkv",".webm",".gif")
    for p in d.iterdir():
        if p.suffix.lower() in exts:
            return p
    return None

# =========================
# Header
# =========================
col_logo, col_title = st.columns([1,6], vertical_alignment="center")
with col_logo:
    if (ROOT / "green.png").exists():
        st.image(str(ROOT / "green.png"), use_container_width=False)
with col_title:
    st.markdown("## 🦜 Indian Ringneck — Segmentation (Streamlit)")
    st.markdown("<div class='caption'>Upload a short clip (10–30s). "
                "The app runs YOLOv8 segmentation + optional tracking and shows results inside a fixed, elegant frame.</div>",
                unsafe_allow_html=True)

# =========================
# Sidebar settings
# =========================
with st.sidebar:
    st.header("Settings")
    disp_w = st.slider("Display width (px)", 480, 1280, DEFAULT_DISPLAY_W, 20,
                       help="Fixed frame width for preview videos/images in the app.")
    conf = st.slider("Confidence", 0.05, 0.95, 0.30, 0.01)
    iou  = st.slider("IoU",        0.10, 0.95, 0.50, 0.01)
    imgsz = st.select_slider("Image size", options=[320,480,640,800,960], value=640)
    tracker = st.selectbox("Tracker", ["(no tracking)","bytetrack.yaml","botsort.yaml"], index=0)
    vid_stride = st.select_slider("Video stride (skip frames)", options=[1,2,3,4,5], value=1)

# CSS را با عرض انتخابی به‌روزرسانی کن
st.markdown(
    f"<style>.video-wrap {{ max-width:{disp_w}px; }}</style>",
    unsafe_allow_html=True
)

# =========================
# Uploader
# =========================
uploaded = st.file_uploader(
    "Choose a video file",
    type=["mp4","mov","m4v","avi","mkv","webm","gif"],
    accept_multiple_files=False
)

# =========================
# Main
# =========================
tmp_in = None
if uploaded:
    tmp_in = MEDIA_DIR / ("input_" + uploaded.name.replace(" ", "_"))
    with open(tmp_in, "wb") as f:
        f.write(uploaded.read())

    st.subheader("Original Preview")
    # پیش‌نمایش را به عرض ثابت ترنسکود کن تا قاب همیشه یکسان بماند
    preview_path = transcode_scale(tmp_in, disp_w)
    st.markdown("<div class='card'><div class='video-wrap'>", unsafe_allow_html=True)
    st.video(str(preview_path))
    st.markdown("</div></div>", unsafe_allow_html=True)

run_btn = st.button("Run Segmentation", type="primary", disabled=not uploaded)

if run_btn:
    if not ensure_ffmpeg():
        st.error("FFmpeg is not installed on this system.")
        st.stop()

    model = load_model()

    # فضای کاری برای این Job
    job_dir = Path(tempfile.mkdtemp(prefix="job_", dir=str(MEDIA_DIR)))
    src_path = job_dir / tmp_in.name
    shutil.copy(tmp_in, src_path)

    st.write("⏳ Processing… this may take a moment.")
    with st.spinner("Running YOLO segmentation" + ("" if tracker == "(no tracking)" else f" + {tracker}")):
        if tracker == "(no tracking)":
            # فقط سگمنتیشن (فریم‌به‌فریم؛ IDها ثابت نیستند)
            # از predict با save=True استفاده می‌کنیم تا ویدیو خروجی ساخته شود
            model.predict(
                source=str(src_path),
                save=True, project=str(job_dir), name="pred",
                conf=conf, iou=iou, imgsz=imgsz, device=DEVICE, vid_stride=vid_stride
            )
        else:
            # سگمنتیشن + ترکینگ (ID ثابت)
            model.track(
                source=str(src_path),
                save=True, project=str(job_dir), name="pred",
                tracker=tracker, persist=True,
                conf=conf, iou=iou, imgsz=imgsz, device=DEVICE, vid_stride=vid_stride
            )

    pred_dir = job_dir / "pred"
    out_raw = find_first_video(pred_dir)
    if not out_raw:
        st.error("No output video was produced. Try a shorter clip or different settings.")
        st.stop()

    # نسخه‌ی اصلی را به MP4 استاندارد تبدیل (برای دانلود)
    out_mp4 = to_mp4_if_needed(out_raw)
    # نسخه‌ی سبک برای نمایش در قاب ثابت UI
    out_preview = transcode_scale(out_mp4, disp_w)

    st.success("Done!")
    st.subheader("Annotated Result")
    st.markdown("<div class='card'><div class='video-wrap'>", unsafe_allow_html=True)
    st.video(str(out_preview))
    st.markdown("</div></div>", unsafe_allow_html=True)

    with open(out_mp4, "rb") as f:
        st.download_button(
            "⬇️ Download annotated video",
            data=f.read(),
            file_name=out_mp4.name,
            mime="video/mp4",
        )

st.caption(
    f"Device: {DEVICE} • Weights: {WEIGHTS} • FFmpeg: {'yes' if ensure_ffmpeg() else 'no'} "
    "• Upload files only (no URLs). IDs change per frame when tracking is disabled."
)
