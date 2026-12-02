"""Turns --source arguments into a webcam index or a list of video files.

Kept separate from app.py so it can be tested without Flask or YOLO installed.
"""
import glob
from pathlib import Path

VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv"}


def expand_sources(values):
    """Webcam index, or video files in order (folders and glob patterns such as *.mp4 or video[2-6].mp4)."""
    if len(values) == 1 and values[0].isdigit():
        return [int(values[0])]
    paths = []
    for value in values:
        if Path(value).is_dir():
            paths += sorted(str(f) for f in Path(value).iterdir() if f.suffix.lower() in VIDEO_EXTENSIONS)
        elif any(c in value for c in "*?["):  # glob wildcards
            paths += sorted(glob.glob(value))
        else:
            paths.append(value)
    return paths
