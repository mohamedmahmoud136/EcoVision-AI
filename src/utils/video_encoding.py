"""Browser-compatible H.264 MP4 encoding and validation helpers."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Any

import cv2


def _resolve_ffmpeg_exe() -> str:
    try:
        import imageio_ffmpeg

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and Path(exe).is_file():
            return exe
    except Exception:
        pass
    on_path = shutil.which("ffmpeg")
    if on_path:
        return on_path
    raise RuntimeError("FFmpeg is not available. Install 'imageio-ffmpeg' or add 'ffmpeg' to PATH.")


def transcode_to_h264_mp4(
    raw_video_path: Path,
    output_mp4_path: Path,
    source_video_path: Path | None = None,
) -> Path:
    """Transcode a raw OpenCV video file to browser-compatible H.264 yuv420p MP4."""
    if not raw_video_path.is_file() or raw_video_path.stat().st_size == 0:
        raise ValueError(f"Raw video file is missing or empty: {raw_video_path}")

    ffmpeg_exe = _resolve_ffmpeg_exe()
    tmp_output = output_mp4_path.with_name(f".{output_mp4_path.stem}.h264.mp4")
    cmd = [
        ffmpeg_exe,
        "-y",
        "-i",
        str(raw_video_path),
    ]
    if source_video_path is not None and source_video_path.is_file():
        cmd.extend(["-i", str(source_video_path), "-map", "0:v:0", "-map", "1:a?"])
    cmd.extend([
        "-vf",
        "pad=ceil(iw/2)*2:ceil(ih/2)*2",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
    ])
    if source_video_path is not None and source_video_path.is_file():
        cmd.extend(["-c:a", "aac", "-shortest"])
    else:
        cmd.append("-an")
    cmd.append(str(tmp_output))

    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0 or not tmp_output.is_file() or tmp_output.stat().st_size == 0:
        tmp_output.unlink(missing_ok=True)
        raise RuntimeError(f"FFmpeg H.264 encoding failed: {proc.stderr.strip()}")

    tmp_output.replace(output_mp4_path)
    raw_video_path.unlink(missing_ok=True)
    return output_mp4_path


def inspect_video_file(video_path: Path) -> dict[str, Any]:
    """Read frame count, FPS, dimensions, and duration from an encoded video file."""
    if not video_path.is_file() or video_path.stat().st_size == 0:
        raise ValueError(f"Output video file is missing or empty: {video_path}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        raise ValueError(f"Could not open output video for verification: {video_path}")
    try:
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    finally:
        cap.release()

    duration = (frame_count / fps) if (frame_count > 0 and fps > 0) else 0.0
    if frame_count <= 0 or duration <= 0 or width <= 0 or height <= 0:
        raise ValueError(
            f"Generated video has invalid metadata (frames={frame_count}, fps={fps}, size={width}x{height})"
        )
    return {
        "file_size_bytes": video_path.stat().st_size,
        "frame_count": frame_count,
        "fps": fps,
        "width": width,
        "height": height,
        "duration_seconds": round(duration, 3),
    }
