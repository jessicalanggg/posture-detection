# EyeBo

A webcam posture checker. It watches you from the side, learns what your own good
posture looks like, and sends a desktop notification when you slouch for too long.

## Install

Needs Python 3.9 to 3.12 (this MediaPipe version doesn't support newer ones).

```
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Run

```
.venv/bin/python human_posture_analysis_video.py
```

Place the camera so it sees your **left side**. The first time, sit up straight for
10 seconds while it calibrates. Your limits are saved in `calibration.json` and reused.

In the video window, press `c` to recalibrate or `q` to quit.

| Option | What it does |
|---|---|
| `--calibrate` | Calibrate again |
| `--calibration-seconds 10` | How long calibration takes |
| `--alert-after 120` | Seconds of bad posture before an alert; repeats while it continues |
| `--source input.mp4` | Use a video file (or another webcam number) |
| `--output output.mp4` | Where to save the annotated video (overwritten each run) |
| `--no-display` | Don't open a video window |

Video files use the tutorial's fixed limits unless you pass `--calibrate`, and never
change your saved calibration.

Notifications work on macOS and Linux (`notify-send`). On Windows it beeps and prints
the message.

## Credit

Based on LearnOpenCV's
[Building a Body Posture Analysis System using MediaPipe](https://learnopencv.com/building-a-body-posture-analysis-system-using-mediapipe/).
The original notebook, `human_posture_analysis.ipynb`, explains the pose detection and
angle calculations.
