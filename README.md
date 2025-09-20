indian Ringneck Segmentation (Streamlit + YOLOv8)

This project is a Streamlit web app for instance segmentation of Indian Ringneck parrots using YOLOv8.
Users can upload their own video files (no URLs) and get annotated segmentation results.
Optionally, tracking can be enabled so IDs remain stable across frames


How to Run the App:
Install requirements (preferably inside a virtualenv):
pip install -r requirements.txt

Make sure weights are available:
weights/best.pt
If not found, the app will automatically fall back to yolov8s-seg.pt (pretrained)
Run the Streamlit app:
streamlit run app_streamlit.py
Open the provided local URL in your browser (default: http://localhost:8501
##################
Usage

Upload a video file

Supported formats: .mp4, .mov, .mkv, .avi, .webm, .m4v, .gif

For best results, use short clips (10–30s).

Adjust settings in the sidebar

Confidence threshold

IoU threshold

Image size

Video stride (skip frames to speed up)

Tracker (choose ByteTrack/BOTSort for consistent IDs, or “no tracking” for segmentation only)

Preview original video

The uploaded video is displayed in a fixed, elegant frame (no A4-stretch).

Run segmentation

Click Run Segmentation

The app will process the video with YOLOv8 and show an annotated result.

View results

Annotated video appears below in the same fixed-size frame.

A download button allows saving the processed video (.mp4) locally.
⚠️ Notes

If tracking is disabled, object IDs are reassigned every frame (IDs change).

If tracking is enabled, IDs stay consistent while the bird moves.

App requires FFmpeg for video handling. Ensure it’s installed on your system.# ringneck-ai-segmentation
