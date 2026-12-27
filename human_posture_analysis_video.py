"""EyeBo: webcam posture checker with personal calibration and desktop alerts.

Based on the LearnOpenCV tutorial "Building a Body Posture Analysis System
using MediaPipe":
https://learnopencv.com/building-a-body-posture-analysis-system-using-mediapipe/
"""
import argparse
import json
import math as m
import platform
import subprocess
import sys
import threading
import time
from pathlib import Path
from statistics import median

import cv2
import mediapipe as mp

CALIBRATION_FILE = Path(__file__).with_name('calibration.json')

# Limits used until the user has calibrated (from the original tutorial).
DEFAULT_LIMITS = {'neck': 40.0, 'torso': 10.0}
# How far past their own calibrated posture someone may lean, in degrees.
NECK_MARGIN = 10.0
TORSO_MARGIN = 7.0

# Shoulders closer together than this (in pixels) means the camera is side-on.
ALIGNED_OFFSET = 100
# Bad posture only counts as over after this many seconds without it, so one
# noisy frame doesn't restart the alert timer.
RECOVERY_SECONDS = 3.0
# Used when the camera or file doesn't report a frame rate.
FALLBACK_FPS = 30.0

FONT = cv2.FONT_HERSHEY_SIMPLEX
RED = (50, 50, 255)
GREEN = (127, 255, 0)
LIGHT_GREEN = (127, 233, 100)
YELLOW = (0, 255, 255)
PINK = (255, 0, 255)

mp_pose = mp.solutions.pose


def findDistance(x1, y1, x2, y2):
    return m.hypot(x2 - x1, y2 - y1)


def findAngle(x1, y1, x2, y2):
    """Degrees between the line from point 1 to point 2 and straight up."""
    return m.degrees(m.atan2(abs(x2 - x1), y1 - y2))


def sendWarning(message, title='EyeBo'):
    """Show a desktop notification without holding up the video."""
    print(f'{title}: {message}', flush=True)
    system = platform.system()
    if system == 'Darwin':
        command = ['osascript',
                   '-e', 'on run argv',
                   '-e', 'display notification (item 1 of argv) '
                         'with title (item 2 of argv) sound name "Ping"',
                   '-e', 'end run',
                   message, title]
    elif system == 'Linux':
        command = ['notify-send', title, message]
    else:
        print('\a', end='', flush=True)  # No built-in notifier: beep instead.
        return

    def run():
        try:
            subprocess.run(command, check=True, capture_output=True, timeout=10)
        except (OSError, subprocess.SubprocessError) as error:
            print(f'Could not show a notification: {error}', file=sys.stderr)

    threading.Thread(target=run).start()


class PostureTimer:
    """Tracks how long posture has been good or bad, and when to alert."""

    def __init__(self, alert_after):
        self.alert_after = alert_after
        self.reset()

    def reset(self):
        self.good_time = 0.0
        self.bad_time = 0.0
        self.not_bad_time = 0.0
        self.next_alert = self.alert_after

    def update(self, is_good, dt):
        """Add dt seconds. is_good is None when nobody is visible.

        Returns True when an alert is due. Alerts repeat every alert_after
        seconds while bad posture continues.
        """
        if is_good is False:
            self.good_time = 0.0
            self.not_bad_time = 0.0
            self.bad_time += dt
            if self.bad_time >= self.next_alert:
                self.next_alert = self.bad_time + self.alert_after
                return True
            return False

        self.good_time = self.good_time + dt if is_good else 0.0
        self.not_bad_time += dt
        if self.not_bad_time >= RECOVERY_SECONDS:
            self.bad_time = 0.0
            self.next_alert = self.alert_after
        return False


class Calibration:
    """Records the user's own good posture for a number of seconds."""

    def __init__(self, seconds):
        self.seconds = seconds
        self.elapsed = 0.0
        self.samples = []

    def add(self, neck, torso, dt):
        self.samples.append((neck, torso))
        self.elapsed += dt

    @property
    def done(self):
        return bool(self.samples) and self.elapsed >= self.seconds

    def limits(self):
        # The median ignores the odd badly detected frame.
        return {'neck': median(s[0] for s in self.samples) + NECK_MARGIN,
                'torso': median(s[1] for s in self.samples) + TORSO_MARGIN}


def loadLimits(path=CALIBRATION_FILE):
    """Return the saved limits, or None if there are none that can be used."""
    try:
        data = json.loads(path.read_text())
        limits = {'neck': float(data['neck']), 'torso': float(data['torso'])}
    except FileNotFoundError:
        return None
    except (OSError, ValueError, KeyError, TypeError):
        print(f'Ignoring unreadable calibration file: {path}', file=sys.stderr)
        return None
    return limits if all(m.isfinite(v) for v in limits.values()) else None


def saveLimits(limits, path=CALIBRATION_FILE):
    try:
        path.write_text(json.dumps(limits, indent=2) + '\n')
    except OSError as error:
        print(f'Could not save calibration: {error}', file=sys.stderr)


def findPoints(landmarks, w, h):
    """Pixel positions of the body points the posture check needs."""
    names = mp_pose.PoseLandmark
    wanted = {'shoulder': names.LEFT_SHOULDER, 'far_shoulder': names.RIGHT_SHOULDER,
              'ear': names.LEFT_EAR, 'hip': names.LEFT_HIP}
    return {key: (int(landmarks.landmark[i].x * w), int(landmarks.landmark[i].y * h))
            for key, i in wanted.items()}


def drawPose(image, points, neck, torso, color, text_color):
    shoulder, ear, hip = points['shoulder'], points['ear'], points['hip']
    # Vertical reference lines are drawn 100px tall.
    above_shoulder = (shoulder[0], shoulder[1] - 100)
    above_hip = (hip[0], hip[1] - 100)

    for start, end in ((shoulder, ear), (shoulder, above_shoulder),
                       (hip, shoulder), (hip, above_hip)):
        cv2.line(image, start, end, color, 4)
    for point in (shoulder, ear, above_shoulder, hip, above_hip):
        cv2.circle(image, point, 7, YELLOW, -1)
    cv2.circle(image, points['far_shoulder'], 7, PINK, -1)

    cv2.putText(image, f'Neck : {int(neck)}  Torso : {int(torso)}', (10, 30),
                FONT, 0.9, text_color, 2)
    cv2.putText(image, str(int(neck)), (shoulder[0] + 10, shoulder[1]),
                FONT, 0.9, text_color, 2)
    cv2.putText(image, str(int(torso)), (hip[0] + 10, hip[1]),
                FONT, 0.9, text_color, 2)


def positiveSeconds(text):
    value = float(text)
    if not (m.isfinite(value) and value > 0):
        raise argparse.ArgumentTypeError('must be more than 0')
    return value


def parseArgs(argv=None):
    parser = argparse.ArgumentParser(description='Posture checker with alerts.')
    parser.add_argument('--source', default='0',
                        help='webcam number or video file (default: webcam 0)')
    parser.add_argument('--output', default='output.mp4',
                        help='where to save the annotated video; overwritten each run')
    parser.add_argument('--alert-after', type=positiveSeconds, default=120, metavar='SECONDS',
                        help='bad posture time before an alert (default: 120)')
    parser.add_argument('--calibrate', action='store_true',
                        help='record your good posture again')
    parser.add_argument('--calibration-seconds', type=positiveSeconds, default=10,
                        metavar='SECONDS', help='how long to calibrate (default: 10)')
    parser.add_argument('--no-display', action='store_true',
                        help="don't open a video window")
    return parser.parse_args(argv)


def main(argv=None):
    args = parseArgs(argv)
    is_webcam = args.source.isdigit()
    if (not is_webcam and Path(args.source).resolve() == Path(args.output).resolve()):
        sys.exit('--source and --output must be different files.')

    cap = cv2.VideoCapture(int(args.source) if is_webcam else args.source)
    if not cap.isOpened():
        hint = ' Check that this app is allowed to use the camera.' if is_webcam else ''
        sys.exit(f'Could not open video source {args.source}.{hint}')

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not (m.isfinite(fps) and fps > 0):
        fps = FALLBACK_FPS

    # Saved limits belong to the webcam user, so video files don't use or
    # replace them.
    limits = loadLimits() if is_webcam else None
    calibration = None
    if args.calibrate or (is_webcam and limits is None):
        calibration = Calibration(args.calibration_seconds)
    limits = limits or DEFAULT_LIMITS

    timer = PostureTimer(args.alert_after)
    video_output = None
    last_frame_at = time.monotonic()

    try:
        with mp_pose.Pose() as pose:
            while True:
                success, image = cap.read()
                if not success:
                    print('No more frames.')
                    break
                h, w = image.shape[:2]
                if video_output is None:
                    video_output = cv2.VideoWriter(
                        args.output, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
                    if not video_output.isOpened():
                        print(f'Could not write {args.output}; not saving video.',
                              file=sys.stderr)

                # Webcams often misreport their frame rate, so use the clock.
                now = time.monotonic()
                dt = now - last_frame_at if is_webcam else 1 / fps
                last_frame_at = now

                landmarks = pose.process(
                    cv2.cvtColor(image, cv2.COLOR_BGR2RGB)).pose_landmarks

                if landmarks is None:
                    if calibration is None:
                        timer.update(None, dt)
                    cv2.putText(image, 'No person detected', (10, 30), FONT, 0.9, RED, 2)
                else:
                    points = findPoints(landmarks, w, h)
                    offset = findDistance(*points['shoulder'], *points['far_shoulder'])
                    aligned = offset < ALIGNED_OFFSET
                    neck = findAngle(*points['shoulder'], *points['ear'])
                    torso = findAngle(*points['hip'], *points['shoulder'])

                    if calibration is not None:
                        drawPose(image, points, neck, torso, YELLOW, YELLOW)
                        if aligned:
                            calibration.add(neck, torso, dt)
                            left = max(0, m.ceil(calibration.seconds - calibration.elapsed))
                            status = f'Calibrating: sit up straight ({left}s)'
                        else:
                            status = 'Calibrating: turn side-on to the camera'
                        cv2.putText(image, status, (10, h - 20), FONT, 0.9, YELLOW, 2)
                        if calibration.done:
                            limits = calibration.limits()
                            calibration = None
                            timer.reset()
                            if is_webcam:
                                saveLimits(limits)
                            print(f"Calibrated: neck limit {limits['neck']:.0f}, "
                                  f"torso limit {limits['torso']:.0f} degrees.", flush=True)
                    else:
                        is_good = neck < limits['neck'] and torso < limits['torso']
                        if timer.update(is_good, dt):
                            sendWarning("You've been in bad posture for "
                                        f'{timer.bad_time:.0f} seconds. Sit up straight!')
                        if is_good:
                            drawPose(image, points, neck, torso, GREEN, LIGHT_GREEN)
                            status = f'Good Posture Time : {timer.good_time:.1f}s'
                        else:
                            drawPose(image, points, neck, torso, RED, RED)
                            status = f'Bad Posture Time : {timer.bad_time:.1f}s'
                        cv2.putText(image, status, (10, h - 20), FONT, 0.9,
                                    GREEN if is_good else RED, 2)

                    cv2.putText(image, f"{int(offset)} {'Aligned' if aligned else 'Not Aligned'}",
                                (w - 250, 60), FONT, 0.9, GREEN if aligned else RED, 2)

                video_output.write(image)

                if not args.no_display:
                    cv2.imshow('EyeBo', image)
                    key = cv2.waitKey(5) & 0xFF
                    if key == ord('q'):
                        break
                    if key == ord('c'):
                        calibration = Calibration(args.calibration_seconds)
                        timer.reset()
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        if video_output is not None:
            video_output.release()
        if not args.no_display:
            cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
