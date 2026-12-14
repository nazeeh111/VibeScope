# Installation and local use

VibeScope uses Python, NumPy/SciPy and OpenCV for measurement, FFmpeg for playback exports, and a small local FastAPI server. A GPU is not required. The interface is static HTML/CSS/JavaScript with no CDN or build step.

## macOS or Linux

Use Python 3.11–3.14 and Git. Python 3.12 is the locally tested runtime.

```bash
git clone https://github.com/nazeeh111/VibeScope.git
cd VibeScope
./setup.sh
./launch.sh
```

Open `http://127.0.0.1:8765`. If it is already occupied, use `./launch.sh --port 8767` and open the matching address. To select a Python executable for setup, use `PYTHON=python3.12 ./setup.sh`.

The launcher reuses `.venv`; it does not install packages on each run. The app binds to loopback only and rejects cross-origin browser requests. Ctrl+C stops it. A successful health check is available at `/api/health`.

## Windows (PowerShell)

```powershell
git clone https://github.com/nazeeh111/VibeScope.git
cd VibeScope
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -e ".[dev]"
.venv\Scripts\python -m vibescope.cli serve
```

Use `.venv\Scripts\python` in place of `.venv/bin/python` in the remaining examples. The CPU implementation is portable; Windows-specific runtime behavior has not been tested locally.

## Data and limits

Uploads, previews and results stay in `runs/` by default. Set `--data-dir PATH` to select another local folder. No video is uploaded to an external service. Treat original recordings as private data and back them up independently.

Each result receives a new directory. CLI output directories must not already exist. Failed analysis removes only its own temporary stage. There is no automatic deletion of successful recordings/results; manage `runs/` yourself when no longer needed.

The default limits are 120 MiB per uploaded video, 900 decoded frames, 1920 pixels on the longest side, and 50 million aggregate decoded pixels. Clips are never silently resized or decimated. Trim/crop a copy of a large recording first. No audio is analyzed or exported.

### Inspect file timing

```sh
vibescope inspect video.mp4
```

The command returns JSON and creates no result directory. It decodes the
whole clip to check dimensions and count, retaining just the first frame.
The workspace uses the same check on import. An observed timing failure
stays attached to this recording after restart, even if the timestamp
reader becomes unavailable. Import the recovered original separately.
Admitted recordings undergo a fresh check at measurement time.

Read `timing.next_step` in the command output and saved report. A duplicate
or backward timestamp identifies the first nonpositive interval. Its
`interval_after_frame` counts from one and `interval_s` is signed.

| Exit | Timing status | Next step |
| ---: | --- | --- |
| 0 | Even presentation intervals and a matching frame count | Verify the physical capture rate independently. |
| 2 | Invalid input or arguments | Check the local path, codec and clip size. |
| 3 | Irregular, duplicate, incomplete or mismatched timestamps | Read `timing.reason`, recover the original clip or use a documented frame-time mapping. |
| 4 | Clock unavailable | Use an FFmpeg build with input frame statistics or install ffprobe. Manual confirmation cannot establish missing evidence. |

With [ffprobe](https://ffmpeg.org/ffprobe.html), VibeScope reads the first
video stream's per-frame `pts_time`. Without it the existing FFmpeg binary
reports [input frame timestamps and their time base](https://ffmpeg.org/ffmpeg.html#Advanced-options)
via `ptsi` and `tbi`. Each check is limited to 30 seconds, the local file
protocol and a read budget of 901 selected video packets or frames. Older
FFmpeg builds can lack these statistics. An unavailable clock stays
unverified, with a warning in the report. A detected timing problem blocks
measurement. Real input always requires an explicit declaration of constant
capture timing.

For a sequence to pass, every interval must be positive and deviate from
the median by less than the larger of 0.1 ms and 2% of the median. If a gap
exceeds that tolerance, `interval_after_frame` gives the one-based frame
before the largest deviation. This is a presentation-clock check. A camera
can drop frames before encoding and save them with uniformly rewritten
timestamps. Slow-motion playback can also have an entirely different rate
from capture. Neither case can be resolved from uniform presentation times
alone.

`imageio-ffmpeg` supplies a separately installed FFmpeg binary for generated playback videos. These browser exports use H264420 CRF8. They are display encodes rather than pixel-identical archival copies; every quantitative estimate precedes re-encoding. Synthetic source generation uses CRF0 coding after RGB→YUV conversion, which is not bit-exact RGB preservation. Odd dimensions are padded by one pixel for video playback; measurement coordinates and units retain the original decoded dimensions.

## Saved work and history

Use the same `serve --data-dir` path after restarting. The CLI startup message prints its resolved workspace path. In the app, expand **Local history**, refresh, open a recording, then open a completed run. Saved measurement and reference regions use original source pixels; scale is mm/px, band is Hz, and timing is the actual capture rate. Reopen restores the saved parameters and evidence warnings; rerunning creates another result rather than replacing the old one.

`vibescope history --data-dir PATH` lists workspace recording IDs as JSON. Add `--recording UUID` to inspect one recording and its run states, then `--run UUID` to read a completed report and its restored parameters. This reads metadata; it does not start playback or register standalone `demo`/`analyze` output folders. The scan stops after 100 directory entries per folder, including unrelated entries.

A completed state means the saved publication passed the current bounded history checks. Partial, unavailable and incompatible states are not completed measurements. Legacy recording metadata can be listed without a new source manifest. A changed source, report, reference or artifact is refused when the local manifest no longer matches. Hashes are consistency checks, not authentication. The separate `/data` delivery route does not revalidate those history snapshots at download time.

The command's `--version`, health endpoint and newly generated report metadata identify current software. Historical reports retain their original version. Invalid analysis input exits 2 with a short refusal; interrupted CLI analysis exits 130 and asks you to inspect the output before retrying. Interruption handling is not crash recovery or a guarantee against partial files under forced termination. Back up original media independently.

## Optional neural baseline and acceleration

Core inference does not import PyTorch. To run the external EulerMormer baseline:

```bash
.venv/bin/python -m pip install -e '.[accelerated]'
```

Follow [the pinned baseline protocol](FOUNDATIONS.md#optional-eulermormer-reproduction). `--device cpu` is the reproducible default. `--device mps` or `--device cuda` selects an available accelerator for the external neural model. Unsupported devices fail rather than silently switching hardware. Availability and performance depend on the local PyTorch build; an accelerator is not a claim of improved measurement accuracy.

## Troubleshooting

| Symptom | Action |
|---|---|
| Address already in use | Choose another `--port`; do not stop an unrelated server. |
| Import failure / too many frames | Trim a copy, retain its actual capture fps and re-import. |
| Variable-rate timing rejected | Export a controlled constant-rate acquisition with documented frame-time mapping. Changing an FPS label cannot repair gaps or aliasing. |
| No resolved frequency | Widen the selected band, include more cycles, improve lighting/texture, check raw displacement and inspect the resolver policy. |
| Unobservable frame | Use a stable textured region without occlusions. The instrument does not insert zero values or silently interpolate missing measurements. |
| Empty baseline / mismatch | Use the current baseline command and the same capture fps, duration, camera/ROI/axis/scale/exposure/method. |
| Slow CPU run | Use a smaller textured ROI and a trimmed clip. Timings depend on system load; NumPy thread counts default to 1 in the launcher. |

For tests and reproduction, see [CONTRIBUTING.md](../CONTRIBUTING.md) and [BENCHMARKS.md](BENCHMARKS.md).
