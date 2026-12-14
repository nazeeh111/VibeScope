"""Presentation clocks and the separate capture clock of reference exports."""
import json
from pathlib import Path
import subprocess
import sys

import pytest

from vibescope import video
from vibescope.cli import _reference_trace
from vibescope.pipeline import analyze

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def test_input_frame_stamps_detect_a_skipped_frame_without_ffprobe(tmp_path, monkeypatch):
    monkeypatch.setattr(video.shutil, "which", lambda name: None)
    source = EXAMPLES / "controlled.mp4"
    times = video.inspect_timing(source, 240)
    if not times["verified"]:
        # Older external binaries can lack -stats_enc_pre. Their timing must
        # stay unverified rather than being inferred from nominal fps.
        options = subprocess.check_output([video.ffmpeg_binary(), "-hide_banner", "-h", "full"])
        if b"stats_enc_pre" not in options:
            pytest.skip("This external FFmpeg lacks input frame statistics")
    assert times["verified"] and times["source"] == "ffmpeg"
    assert times["fps_from_timestamps"] == pytest.approx(60)
    gap = tmp_path / "gap.mp4"
    subprocess.run([
        video.ffmpeg_binary(), "-nostdin", "-v", "error", "-i", str(source),
        "-vf", "select='not(eq(n,89))'", "-fps_mode", "passthrough",
        "-c:v", "libx264", "-threads", "2", str(gap),
    ], check=True, timeout=30)
    result = video.inspect_timing(gap, 239)
    assert not result["verified"] and result["variable_rate"]
    assert result["timestamp_count"] == 239
    assert result["blocked"] and result["interval_after_frame"] == 89
    assert result["interval_s"] == pytest.approx(2 / 60)
    assert "constant-rate" in result["next_step"]
    output = tmp_path / "rejected"
    with pytest.raises(ValueError, match="Variable-rate"):
        analyze(gap, output, [152, 108, 32, 48], fps_override=60, assume_cfr=True)
    assert not output.exists()

    # Test the local HTTP routes in process and reopen without rewriting input.
    from fastapi.testclient import TestClient
    from vibescope.server import create_app

    root = tmp_path / "workspace"
    with TestClient(create_app(root)) as client, gap.open("rb") as stream:
        upload = client.post("/api/upload", files={"file": ("gap.mp4", stream, "video/mp4")})
        assert upload.status_code == 200
        source = upload.json()
        assert source["timing"]["blocked"]
        assert "frame 89" in source["warnings"][-1]
        response = client.post("/api/analyze", json={
            "video_id": source["id"], "roi": [152, 108, 32, 48],
            "assume_cfr": True, "fps_override": 60,
        })
        assert response.status_code == 422 and "frame 89" in response.json()["detail"]
    def timeout(*args):
        raise subprocess.TimeoutExpired("ffmpeg", 30)

    monkeypatch.setattr(video, "_frame_times", timeout)
    with TestClient(create_app(root)) as reopened:
        response = reopened.post("/api/analyze", json={
            "video_id": source["id"], "roi": [152, 108, 32, 48],
            "assume_cfr": True, "fps_override": 60,
        })
        assert response.status_code == 422 and "frame 89" in response.json()["detail"]
        history = reopened.get("/api/history/" + source["id"]).json()
        assert history["runs"] == []
        assert history["source"]["timing"] == source["timing"]
    assert (root / source["id"] / "input.video").read_bytes() == gap.read_bytes()


def test_direct_inspection_requires_the_entire_decoded_clip(monkeypatch):
    path = EXAMPLES / "controlled.mp4"
    monkeypatch.setattr(video, "_frame_times", lambda *args: [n / 60 for n in range(239)])
    timing = video.inspect_timing(path)
    assert not timing["verified"] and timing["blocked"]
    assert "239 timestamps for 240 decoded" in timing["reason"]


def test_fresh_clock_can_stop_a_previously_admitted_recording(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from vibescope.server import create_app

    path = EXAMPLES / "controlled.mp4"
    with TestClient(create_app(tmp_path)) as client, path.open("rb") as stream:
        monkeypatch.setattr(video, "_frame_times", lambda *args: [n / 60 for n in range(240)])
        source = client.post("/api/upload", files={"file": ("test.mp4", stream, "video/mp4")}).json()
        assert source["timing"]["verified"]
        monkeypatch.setattr(video, "_frame_times", lambda *args: [n / 60 for n in range(239)])
        response = client.post("/api/analyze", json={
            "video_id": source["id"], "roi": [152, 108, 32, 48],
            "assume_cfr": True, "fps_override": 60,
        })
        assert response.status_code == 422 and "239 timestamps" in response.json()["detail"]
        assert client.get("/api/history/" + source["id"]).json()["runs"] == []


@pytest.mark.parametrize("problem", ["field", "null", "nan", "count", "duplicate", "backward", "timeout", "absent"])
def test_incomplete_probe_does_not_verify_a_subset(monkeypatch, problem):
    frames = [{"pts_time": str(i / 60)} for i in range(40)]
    if problem == "field":
        frames[-1].clear()
    if problem == "null":
        frames[-1]["pts_time"] = None
    if problem == "nan":
        frames[-1]["pts_time"] = "nan"
    if problem == "count":
        frames.pop()
    if problem == "absent":
        frames = [{} for _ in frames]
    if problem in ("duplicate", "backward"):
        frames[-1] = frames[-2 if problem == "duplicate" else -3]

    def probe(*args, **kwargs):
        if problem == "timeout":
            raise subprocess.TimeoutExpired("ffprobe", 30)
        return json.dumps({"frames": frames}).encode()

    monkeypatch.setattr(video.shutil, "which", lambda name: "ffprobe")
    monkeypatch.setattr(video.subprocess, "check_output", probe)
    timing = video.inspect_timing("input.mp4", 40)
    assert timing["verified"] is False
    assert timing["blocked"] == (problem not in ("timeout", "absent"))
    assert timing["next_step"]
    if problem == "absent":
        assert "timestamped" in timing["next_step"]
    if problem == "timeout":
        assert "ffprobe" in timing["next_step"]
    if problem in ("duplicate", "backward"):
        assert timing["variable_rate"] is True
        assert timing["interval_after_frame"] == 39
        assert "frame 39" in timing["reason"]
        assert timing["interval_s"] == pytest.approx(0 if problem == "duplicate" else -1 / 60)
    json.dumps(timing, allow_nan=False)


def test_reference_clock_matches_declared_rate_and_rejects_a_missing_sample(tmp_path):
    source = EXAMPLES / "measurement" / "displacement.csv"
    assert len(_reference_trace(source, 60)) == 240
    with pytest.raises(ValueError, match="--fps"):
        _reference_trace(source, 30)
    lines = source.read_text().splitlines()
    broken = tmp_path / "skipped.csv"
    broken.write_text("\n".join(lines[:30] + lines[31:]))
    with pytest.raises(ValueError, match="skipped.csv"):
        _reference_trace(broken, 60)
    legacy = tmp_path / "legacy.csv"
    legacy.write_text("raw_displacement_px\n0.125\n0.25\n")
    assert _reference_trace(legacy, 60).tolist() == [0.125, 0.25]


@pytest.mark.parametrize("field", ["time_s", "raw_displacement_px"])
def test_duplicate_reference_headers_do_not_choose_one_column(tmp_path, field):
    path = tmp_path / "duplicate.csv"
    path.write_text(f'time_s,raw_displacement_px,"{field}"\n0,0.2,0.1\n', encoding="utf-8-sig")
    with pytest.raises(ValueError, match="at most one time_s"):
        _reference_trace(path, 60)


def test_quoted_bom_reference_matches_plain_and_rejects_a_gap(tmp_path):
    source = EXAMPLES / "measurement" / "displacement.csv"
    path = tmp_path / "quoted.csv"
    lines = source.read_text().replace("time_s,", '"time_s",').splitlines()
    path.write_text("\n".join(lines), encoding="utf-8-sig")
    assert _reference_trace(path, 60).tolist() == _reference_trace(source, 60).tolist()
    lines.pop(49)
    path.write_text("\n".join(lines), encoding="utf-8-sig")
    with pytest.raises(ValueError, match="--fps"):
        _reference_trace(path, 60)


def test_preview_and_capture_override_leave_the_presentation_clock_alone():
    import numpy as np

    path = EXAMPLES / "controlled.mp4"
    frames, info = video.metadata(path)
    preview, imported = video.metadata(path, fps_override=120, preview=True)
    assert len(preview) == 1 and imported["frame_count"] == len(frames) == 240
    assert np.array_equal(preview[0], frames[0])
    assert imported["fps"] == 120 and imported["duration"] == 2
    assert info["timing"] == imported["timing"]
    if imported["timing"]["verified"]:
        assert imported["timing"]["fps_from_timestamps"] == pytest.approx(60, rel=1e-5)


@pytest.mark.parametrize("code", [0, 3, 4])
def test_inspect_output_and_exit_codes(code, monkeypatch, capsys):
    from vibescope.cli import main

    def frame_clock(path, probe):
        if code == 4:
            raise subprocess.TimeoutExpired("ffprobe", 30)
        return [(n + int(code == 3 and n >= 89)) / 60 for n in range(240)]

    monkeypatch.setattr(video, "_frame_times", frame_clock)
    monkeypatch.setattr(sys, "argv", ["vibescope", "inspect", str(EXAMPLES / "controlled.mp4")])
    if code:
        with pytest.raises(SystemExit) as failure:
            main()
        assert failure.value.code == code
    else:
        main()
    result = json.loads(capsys.readouterr().out)
    assert result["timing"]["verified"] == (code == 0)
    assert result["timing"]["blocked"] == (code == 3)
    assert result["timing"]["next_step"]
    assert result["frame_count"] == 240


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig"])
def test_irregular_reference_blocks_cli_model_publication(tmp_path, monkeypatch, capsys, encoding):
    from vibescope.cli import main

    original = EXAMPLES / "measurement" / "displacement.csv"
    lines = original.read_text().splitlines()
    edited = tmp_path / "edited.csv"
    edited.write_text("\n".join(lines[:49] + lines[50:]), encoding=encoding)
    target = tmp_path / "reference.json"
    monkeypatch.setattr(sys, "argv", ["vibescope", "baseline", str(edited), *[str(original)] * 14,
                                     "--fps", "60", "--scope", "fixture", "--output", str(target)])
    with pytest.raises(SystemExit) as failure:
        main()
    assert failure.value.code == 2
    assert "edited.csv" in capsys.readouterr().err
    assert not target.exists()
