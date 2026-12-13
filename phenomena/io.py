"""Reading and writing clips."""
import os
import shutil
import subprocess
import tempfile

import cv2
import numpy as np


MAX_SIDE = 640  # larger clips are scaled down: the analysis works per pixel


def _read(path, max_frames, max_side):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames = []
    while cap.isOpened() and (max_frames is None or len(frames) < max_frames):
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]
        scale = min(1.0, max_side / max(w, h))
        # even sizes, so the result can be written back as H.264
        size = (max(2, int(w * scale / 2) * 2), max(2, int(h * scale / 2) * 2))
        if size != (w, h):
            frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
        frames.append(frame)
    cap.release()
    return frames, fps


def read_video(path, max_frames=None, max_side=MAX_SIDE):
    if not os.path.isfile(path):
        raise SystemExit(f"no such file: {path}")
    frames, fps = _read(path, max_frames, max_side)
    if not frames and shutil.which("ffmpeg"):
        # A format OpenCV cannot decode here (e.g. Ogg Theora): convert it with ffmpeg first.
        fd, tmp = tempfile.mkstemp(suffix=".mp4")
        os.close(fd)
        try:
            done = subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", path, "-an", "-pix_fmt", "yuv420p", "-q:v", "2", tmp])
            if done.returncode == 0:
                frames, fps = _read(tmp, max_frames, max_side)
        finally:
            os.remove(tmp)
    if len(frames) < 3:
        raise SystemExit(f"could not read a video with at least 3 frames from: {path}")
    return frames, fps


def write_video(path, frames, fps):
    """Write BGR uint8 frames. Tries H.264 first, then MPEG-4. Returns the codec used."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    h, w = frames[0].shape[:2]
    for codec in ("avc1", "mp4v"):
        writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*codec), fps, (w, h))
        if not writer.isOpened():
            continue
        for frame in frames:
            writer.write(np.ascontiguousarray(frame))
        writer.release()
        if os.path.getsize(path) > 0:
            return codec
    raise SystemExit(f"could not write video: {path}")
