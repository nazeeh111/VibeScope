"""Bounded local decoding and browser-compatible exports. No remote video URLs."""

from __future__ import annotations
import json
import shutil
import subprocess
from pathlib import Path
import cv2
import numpy as np

MAX_FRAMES = 900
MAX_PIXELS = 50_000_000  # aggregate decoded image pixels (~150 MB uint8 RGB)
MAX_DIMENSION = 1920


def ffmpeg_binary():
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


def encode_video(path, frames, fps, lossless=False):
    """Encode playback frames; optional CRF0 is lossless YUV coding, not RGB identity.

    Browser exports use CRF8/H264420. Odd dimensions receive one padding pixel.
    Every physical estimate precedes this display encoding.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    first = np.asarray(frames[0])
    h, w = first.shape[:2]
    command = [
        ffmpeg_binary(),
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{w}x{h}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-crf",
        "0" if lossless else "8",
        "-preset",
        "fast",
        "-threads",
        "2",
        "-pix_fmt",
        "yuv420p",
        "-vf",
        "pad=ceil(iw/2)*2:ceil(ih/2)*2",
        "-movflags",
        "+faststart",
        str(path),
    ]
    process = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        for frame in frames:
            process.stdin.write(np.asarray(frame, dtype=np.uint8).tobytes())
        process.stdin.close()
        error = process.stderr.read().decode()
        if process.wait() != 0:
            raise ValueError(f"Video encoding failed: {error[-400:]}")
    except Exception:
        process.kill()
        process.wait()
        raise
    return str(path)


def _frame_times(path, probe):
    """Read presentation time, never the output encoder's resampled clock."""
    path = str(Path(path).resolve())
    if probe:
        data = subprocess.check_output(
            [probe, "-v", "error", "-protocol_whitelist", "file",
             "-select_streams", "v:0", "-read_intervals", f"%+#{MAX_FRAMES + 1}",
             "-show_entries", "frame=pts_time", "-of", "json", path],
            timeout=30, stderr=subprocess.DEVNULL,
        )
        # Missing fields invalidate the probe. Never verify a filtered subset.
        times = []
        for frame in json.loads(data)["frames"]:
            try:
                times.append(float(frame["pts_time"]))
            except (KeyError, TypeError, ValueError):
                times.append(float("nan"))
        return times

    # imageio-ffmpeg bundles ffmpeg but generally not ffprobe. Input PTS and
    # time base avoid rounded decimal times and the output stream's cadence.
    data = subprocess.check_output(
        [ffmpeg_binary(), "-nostdin", "-v", "error", "-protocol_whitelist", "file",
         "-threads", "1", "-i", path, "-map", "0:v:0", "-fps_mode", "passthrough",
         "-frames:v", str(MAX_FRAMES + 1), "-stats_enc_pre", "pipe:1",
         "-stats_enc_pre_fmt", "{ptsi} {tbi}", "-f", "null", "-"],
        timeout=30, stderr=subprocess.DEVNULL,
    )
    stamps = []
    for line in data.splitlines():
        pts, base = line.split()
        num, den = map(int, base.split(b"/"))
        tick = int(pts)
        if num <= 0 or den <= 0 or tick in (2**63 - 1, -(2**63)):
            stamps.append(float("nan"))
        else:
            stamps.append(tick * num / den)
    return stamps


RECOVER_TIMING = (
    "Use the original constant-rate recording. Overriding FPS cannot restore missing samples."
)


def inspect_timing(path, frame_count=None):
    """Compare all available presentation intervals against the decoded sequence."""
    if frame_count is None:
        _, _, frame_count = _decode(path, fps_override=None, preview=True)
    probe = shutil.which("ffprobe")
    source = "ffprobe" if probe else "ffmpeg"
    try:
        stamps = np.asarray(_frame_times(path, probe), dtype=float)
    except (OSError, RuntimeError, subprocess.SubprocessError, ValueError, KeyError,
            TypeError, AttributeError, OverflowError):
        return dict(verified=False, source=source, blocked=False,
                    reason="Could not read presentation timestamps.",
                    next_step="Retry with ffprobe or an FFmpeg build with input frame statistics.")
    evidence = dict(source=source, timestamp_count=len(stamps))
    if not len(stamps) or np.isnan(stamps).all():
        return dict(**evidence, verified=False, blocked=False,
                    reason="No presentation timestamps available.",
                    next_step="Use the original timestamped recording and verify its capture rate.")
    evidence["next_step"] = RECOVER_TIMING
    if len(stamps) != frame_count:
        return dict(**evidence, verified=False, blocked=True, invalid_timestamps=True,
                    reason=f"Read {len(stamps)} timestamps for {frame_count} decoded frames.")
    if len(stamps) > MAX_FRAMES or not np.isfinite(stamps).all():
        return dict(**evidence, verified=False, blocked=True, invalid_timestamps=True,
                    reason="The file has excess frames or incomplete timestamps.")
    if len(stamps) < 6:
        evidence["next_step"] = "Inspect a longer original clip with presentation timestamps."
        return dict(**evidence, verified=False, blocked=False, reason="Too few timestamps.")
    with np.errstate(over="ignore", invalid="ignore"):
        intervals = np.diff(stamps)
    invalid = np.flatnonzero(~np.isfinite(intervals) | (intervals <= 0))
    if invalid.size:
        i = int(invalid[0])
        evidence["interval_after_frame"] = i + 1
        problem = "Unrepresentable timestamp interval"
        if np.isfinite(intervals[i]):
            evidence["interval_s"] = float(intervals[i])
            problem = "Duplicate timestamp" if intervals[i] == 0 else "Backward timestamp"
        return dict(**evidence, verified=False, blocked=True, variable_rate=True,
                    invalid_timestamps=True, reason=f"{problem} after frame {i+1}.")
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        median = float(np.median(intervals))
        fps = float(1 / np.mean(intervals))
    if not np.isfinite([median, fps]).all() or fps <= 0:
        return dict(**evidence, verified=False, blocked=True, invalid_timestamps=True,
                    reason="Video timestamp intervals cannot be represented.")
    tolerance = max(.0001, median * .02)
    deviations = np.abs(intervals - median)
    i = int(deviations.argmax())
    deviation = float(deviations[i])
    uniform = deviation < tolerance
    evidence.update(median_interval_s=median, max_interval_deviation_s=deviation,
                    tolerance_s=tolerance, fps_from_timestamps=fps)
    if uniform:
        evidence["next_step"] = "Confirm the physical capture rate independently before measuring."
    else:
        evidence.update(interval_after_frame=i + 1, interval_s=float(intervals[i]),
                        reason=f"Irregular interval after frame {i+1}: {intervals[i]*1000:.3f} ms "
                               f"against a {median*1000:.3f} ms median.")
    return dict(**evidence, verified=uniform, variable_rate=not uniform, blocked=not uniform)


def _decode(path, fps_override, preview):
    if not Path(path).is_file():
        raise ValueError("Choose an existing local video file.")
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(
            "Video could not be decoded. Use a local MP4, MOV or AVI file."
        )
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    if fps_override is not None:
        fps = float(fps_override)
    if not np.isfinite(fps) or fps <= 0 or fps > 2000:
        cap.release()
        raise ValueError(
            "A valid capture frame rate is required (not slow-motion playback rate)."
        )
    frames = []
    total = count = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            h, w = frame.shape[:2]
            if frames and (h, w) != frames[0].shape[:2]:
                raise ValueError("Video dimensions change between frames. Export a fixed-size copy.")
            total += h * w
            count += 1
            if (
                max(h, w) > MAX_DIMENSION
                or count > MAX_FRAMES
                or total > MAX_PIXELS
            ):
                raise ValueError(
                    "Video exceeds the local processing limit (900 frames, 1920 px side, 50 million total pixels). Trim/crop a copy first; no frames were silently skipped."
                )
            # Count and validate every decoded frame even for import and inspection.
            if not preview or count == 1:
                frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    finally:
        cap.release()
    if count < 40:
        raise ValueError("Use at least 40 decoded frames.")
    return np.asarray(frames), fps, count


def read_video(path, fps_override=None):
    frames, fps, _ = _decode(path, fps_override, preview=False)
    return frames, fps


def metadata(path, fps_override=None, *, preview=False):
    """Validate the entire clip. Preview mode retains only frame one for display."""
    frames, fps, n = _decode(path, fps_override, preview)
    h, w = frames.shape[1:3]
    timing = inspect_timing(path, n)
    return frames, dict(
        fps=fps, frame_count=n, width=w, height=h, duration=n / fps, timing=timing
    )
