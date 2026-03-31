# Exam Guard

Exam Guard is a single-file Python exam-monitoring app.
The whole program logic lives in `app.py`, and it is designed to run directly with normal Python on Windows without a local `.venv`.

## What It Does

Exam Guard watches a live webcam feed and raises alerts when it sees suspicious behavior such as:

- looking left or right for too long
- turning the head away from center
- more than one face in view
- no face in view for a long time
- strong repeated movement
- another person in the frame
- a mobile phone in the frame

It also records a session summary with timestamps, events, risk score history, optional video, and snapshots.

## Why This Version Is Faster

This build was tuned specifically to reduce lag on normal laptops:

- lower default camera resolution
- lower default FPS
- reduced webcam buffer size
- face analysis on resized frames
- face detection reused across frames
- person and phone detection runs in the background
- object detection is sampled every few frames instead of every frame
- no heavy PyTorch runtime inside the project

The result is a smoother preview while keeping strong enough monitoring for a practical demo.

## Single-File Design

Core files:

```text
PROJECT 3/
|-- app.py
`-- README.md
```

After the first YOLO-enabled run, the app may also keep a small local model file:

```text
yolov5n.onnx
```

Runtime output is created only when you run the app:

```text
sessions/
```

If the YOLO model file is missing, `app.py` downloads it automatically on first use.

## No .venv Required

Run the app directly:

```powershell
py app.py
```

If `opencv-python` or `numpy` are missing, the script installs them automatically for the current user, then restarts itself.
By default, the app also tries to choose the best front-facing camera automatically.

You do not need:

- `.venv`
- `requirements.txt`
- a second launcher script

## Features

- single-file Python app
- webcam live preview
- close button inside the preview window
- face presence detection
- multi-face detection
- eye movement estimation using pupil balance
- head direction estimation
- suspicious movement detection
- person detection
- phone detection
- alert scoring with low, medium, and high risk levels
- session report generation
- optional video recording and event snapshots

## Quick Start

Standard run:

```powershell
py app.py
```

This default mode scans available cameras quickly and prefers the one that sees a clear centered face, which usually matches the front webcam.

No preview window:

```powershell
py app.py --no-preview
```

Start in fullscreen:

```powershell
py app.py --fullscreen
```

Fastest practical mode:

```powershell
py app.py --no-record --width 854 --height 480 --detection-stride 8 --face-detection-stride 3 --analysis-width 512
```

Disable person and phone detection:

```powershell
py app.py --no-yolo
```

Use another webcam:

```powershell
py app.py --camera-index 1
```

Run for one minute only:

```powershell
py app.py --max-seconds 60
```

Regenerate a report for the latest saved session:

```powershell
py app.py report
```

## Controls

While the preview window is open, you can stop monitoring by:

- clicking the red `Close` button
- pressing `f` to toggle fullscreen
- pressing `q`
- pressing `Esc`

## Output

Each recorded session creates a folder under `sessions/` that may include:

- `session.mp4`
- `summary.json`
- `events.json`
- `events.csv`
- `timeline.json`
- `report.md`
- `report.json`
- `snapshots/`

## Performance Tips

If your device is still slow, try:

```powershell
py app.py --no-record
py app.py --width 854 --height 480
py app.py --detection-stride 8
py app.py --face-detection-stride 3
py app.py --analysis-width 512
```

Best balance of speed and accuracy:

```powershell
py app.py --width 854 --height 480 --fps 12 --detection-stride 6 --face-detection-stride 2 --analysis-width 576
```

## Accuracy Tips

For better results:

- keep the room well lit
- keep the webcam stable
- sit in front of the camera
- avoid strong backlight behind the student
- make sure the phone is visible if you want the detector to catch it

## Notes

- This is a lightweight computer-vision monitoring tool, not a production proctoring platform.
- Eye movement and head direction are heuristic signals, not medical-grade gaze tracking.
- Phone detection quality depends on camera quality, lighting, and how visible the phone is.
- The first run may take longer because packages or the model may be downloaded automatically.

## 👨‍💻 Author

**Beshoy**  
 Python Developer | Passionate about building practical tools  
📌 [GitHub Profile](https://github.com/BeshoyHanna-BH)
