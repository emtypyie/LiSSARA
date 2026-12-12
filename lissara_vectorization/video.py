"""Frame by frame line-art rendering with the source clip's soundtrack."""

from __future__ import annotations

from pathlib import Path
import subprocess
import tempfile

import cv2
import numpy as np

from lissara_equations import evaluate_bezier
from lissara_vectorization import fit_bezier_adaptive
from lissara_vectorization.edge_tracing import (
    detect_classical_edges,
    filter_edge_paths,
    smooth_edge_path,
    trace_edge_paths,
)


def _ffmpeg_executable() -> str:
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def render_video(input_path, output_path, *, smoothing=0.65, progress=None):
    """Vectorize each video frame and mux the original audio into an MP4."""
    source_path, target_path = Path(input_path), Path(output_path)
    if smoothing < 0:
        raise ValueError("smoothing must be non-negative")
    capture = cv2.VideoCapture(str(source_path))
    if not capture.isOpened():
        raise ValueError(f"could not open video: {source_path}")
    fps = capture.get(cv2.CAP_PROP_FPS)
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if not (fps > 0 and width > 0 and height > 0):
        capture.release()
        raise ValueError("video has invalid frame dimensions or frame rate")

    target_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="lissara-clip-") as work:
        silent_path = Path(work) / "line-art.mp4"
        writer = cv2.VideoWriter(
            str(silent_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
        )
        if not writer.isOpened():
            capture.release()
            raise RuntimeError("could not initialize the video encoder")
        frame_index = 0
        try:
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                edges = detect_classical_edges(gray, blur_sigma=0.35)
                paths = filter_edge_paths(
                    trace_edge_paths(edges, gap_tolerance=1), width, height,
                    min_length=3.0, frame_margin=1,
                )
                canvas = np.full((height, width, 3), 255, dtype=np.uint8)
                for path in paths:
                    points = smooth_edge_path(path, sigma=smoothing)["points"]
                    segments = fit_bezier_adaptive(
                        points, tolerance=1.5, max_segments=24, max_depth=8
                    )
                    for segment in segments:
                        samples = [evaluate_bezier(t / 16, segment) for t in range(17)]
                        coords = np.rint(samples).astype(np.int32).reshape((-1, 1, 2))
                        cv2.polylines(canvas, [coords], False, (25, 21, 23), 1,
                                      lineType=cv2.LINE_AA)
                writer.write(canvas)
                frame_index += 1
                if progress is not None and frame_count > 0:
                    progress(frame_index, frame_count)
        finally:
            writer.release()
            capture.release()
        if frame_index == 0:
            raise ValueError("video did not contain any decodable frames")

        command = [
            _ffmpeg_executable(), "-y", "-i", str(silent_path), "-i", str(source_path),
            "-map", "0:v:0", "-map", "1:a?", "-c:v", "libx264", "-preset", "fast",
            "-pix_fmt", "yuv420p", "-c:a", "aac", "-movflags", "+faststart",
            str(target_path),
        ]
        result = subprocess.run(command, capture_output=True, text=True)
        if result.returncode:
            raise RuntimeError("audio/video encoding failed: " + result.stderr[-2000:])
    return {"output": str(target_path), "frames": frame_index, "fps": fps,
            "audio_preserved": True}
