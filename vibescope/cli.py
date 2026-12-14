from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
from . import __version__


def _reference_trace(path, fps):
    """Check the clock in VibeScope exports, retaining legacy displacement-only CSVs."""
    import numpy as np

    # genfromtxt silently renames duplicate fields. Check the actual CSV header
    # before deciding whether this is a legacy displacement-only recording.
    samples, times = [], []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.reader(stream, skipinitialspace=True, strict=True)
        try:
            fields = [field.strip() for field in next(rows, [])]
            if fields.count("raw_displacement_px") != 1 or fields.count("time_s") > 1:
                raise ValueError(
                    f"{path.name} needs one raw_displacement_px and at most one time_s column."
                )
            signal = fields.index("raw_displacement_px")
            clock = fields.index("time_s") if "time_s" in fields else None
            for row in rows:
                if not row:
                    continue
                if len(row) != len(fields):
                    raise ValueError(f"{path.name} has incomplete columns on line {rows.line_num}.")
                try:
                    samples.append(float(row[signal]))
                    if clock is not None:
                        times.append(float(row[clock]))
                except ValueError as error:
                    raise ValueError(f"{path.name} has an invalid sample on line {rows.line_num}.") from error
        except csv.Error as error:
            raise ValueError(f"{path.name} has malformed CSV on line {rows.line_num}.") from error
    if clock is not None:
        if not np.isfinite(times).all() or not np.allclose(
            np.diff(times) * fps, 1.0, rtol=1e-4, atol=1e-8
        ):
            raise ValueError(
                f"{path.name} has missing or irregular times or disagrees with --fps. "
                "Use complete same-rate exports from one acquisition setup."
            )
    return np.asarray(samples, dtype=float)


def main():
    parser = argparse.ArgumentParser(
        prog="vibescope",
        description="Measure original-frame image-plane motion locally; visualization gain is separate.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="\n".join([
            "Start: vibescope serve --data-dir runs",
            "Reopen: use that same --data-dir after restarting, then Local history.",
            "CLI: vibescope history --data-dir runs --recording UUID --run UUID",
            "Use synthetic inputs for a first run. Physical calibration and diagnosis are not established.",
        ]),
    )
    parser.add_argument("--version", action="version", version=f"VibeScope {__version__}")
    sub = parser.add_subparsers(dest="command")
    serve = sub.add_parser("serve", help="Launch local workspace (default)")
    serve.add_argument("--port", type=int, default=8765)
    serve.add_argument("--data-dir", type=Path, default=Path("runs"),
                       help="Persistent workspace (default: runs); reuse this path to reopen recordings and runs")
    demo = sub.add_parser(
        "demo", help="Generate a labeled controlled synthetic recording"
    )
    demo.add_argument(
        "--output", type=Path, default=Path("runs/demo"),
        help="New demo destination (default: runs/demo); existing recordings are preserved",
    )
    inspect = sub.add_parser("inspect", help="Read frame timing as JSON without measuring or exporting",
                             description="Exit 0 for even presentation intervals, 3 for blocked timing, "
                                         "4 if unverified, or 2 for input errors. Capture rate remains unverified.")
    inspect.add_argument("video", type=Path)
    measure = sub.add_parser("analyze", help="Measure a local original video")
    measure.add_argument("video", type=Path)
    measure.add_argument("--output", type=Path, required=True, help="New result directory; existing outputs are preserved")
    measure.add_argument("--roi", nargs=4, type=int, required=True, metavar=("X", "Y", "WIDTH", "HEIGHT"),
                         help="Measurement rectangle in original source pixels")
    measure.add_argument("--reference-roi", nargs=4, type=int, metavar=("X", "Y", "WIDTH", "HEIGHT"),
                         help="Independent stationary rectangle in original source pixels")
    measure.add_argument("--axis", choices=["x", "y"], default="x")
    measure.add_argument("--band", nargs=2, type=float, default=[4, 12], metavar=("LOW_HZ", "HIGH_HZ"),
                         help="Frequency band in Hz, below half the capture rate (default: 4 12)")
    measure.add_argument("--gain", type=float, default=20,
                         help="Visualization magnification only; never scales measurements (default: 20)")
    measure.add_argument(
        "--method", choices=["classical", "phase", "learned"], default="classical"
    )
    measure.add_argument("--mm-per-px", type=float,
                         help="Independently calibrated in-plane mm/px scale; omitted means pixel amplitude")
    measure.add_argument("--fps", type=float, help="Actual capture rate in frames/s, not slow-motion playback rate")
    measure.add_argument("--confirm-cfr", action="store_true",
                         help="Declare constant capture timing; does not repair detected timing gaps")
    measure.add_argument(
        "--synthetic",
        action="store_true",
        help="Label input synthetic; never use for a real recording",
    )
    measure.add_argument("--ringdown", action="store_true")
    measure.add_argument(
        "--baseline",
        type=Path,
        help="Same-setup healthy reference model from baseline command",
    )
    measure.add_argument(
        "--baseline-scope",
        help="Exact scope string confirming identical acquisition setup",
    )
    baseline = sub.add_parser(
        "baseline",
        help="Train healthy-reference novelty model from >=15 original measurement CSVs",
    )
    baseline.add_argument("csvs", nargs="+", type=Path)
    baseline.add_argument("--fps", type=float, required=True)
    baseline.add_argument("--scope", required=True)
    baseline.add_argument("--output", type=Path, required=True)
    history = sub.add_parser(
        "history", help="List or reopen a workspace's recording/run metadata as JSON",
        description="Read workspace history as JSON. Reuse the server's --data-dir; standalone analyze outputs are separate.",
    )
    history.add_argument("--data-dir", type=Path, default=Path("runs"))
    history.add_argument("--recording", help="Recording UUID from the workspace history list")
    history.add_argument("--run", help="Completed run UUID; requires --recording")
    args = parser.parse_args()
    if (
        args.command in (None, "serve")
        and not 1 <= getattr(args, "port", 8765) <= 65535
    ):
        parser.error("Port must be between 1 and 65535.")
    if args.command in (None, "serve"):
        import uvicorn
        from .server import create_app

        port = getattr(args, "port", 8765)
        data_dir = getattr(args, "data_dir", Path("runs")).resolve()
        print(
            f"VibeScope {__version__} → http://127.0.0.1:{port}\n"
            f"Workspace: {data_dir}\n"
            "Local processing. Ctrl+C to stop; reuse this workspace to reopen runs.",
            flush=True,
        )
        uvicorn.run(
            create_app(data_dir),
            host="127.0.0.1",
            port=port,
        )
    elif args.command == "demo":
        from .synthetic import make_demo

        try:
            path, _ = make_demo(args.output)
        except ValueError as error:
            parser.error(str(error))
        print(path)
    elif args.command == "inspect":
        from .video import metadata

        try:
            _, info = metadata(args.video, preview=True)
        except (ValueError, OSError) as error:
            parser.error(str(error))
        print(json.dumps(info, indent=2, allow_nan=False))
        if info["timing"].get("blocked"):
            raise SystemExit(3)
        if not info["timing"].get("verified"):
            raise SystemExit(4)
    elif args.command == "analyze":
        from .pipeline import analyze

        if args.baseline and not args.baseline_scope:
            parser.error(
                "Confirm identical acquisition using --baseline-scope with the exact reference scope."
            )
        try:
            result = analyze(
                args.video,
                args.output,
                args.roi,
                args.reference_roi,
                args.axis,
                *args.band,
                args.gain,
                args.mm_per_px,
                args.method,
                args.ringdown,
                args.fps,
                args.confirm_cfr,
                "synthetic" if args.synthetic else "user_recording",
                args.baseline,
                baseline_scope=args.baseline_scope,
            )
        except (ValueError, OSError) as error:
            parser.error(str(error))
        except KeyboardInterrupt:
            parser.exit(130, "VibeScope: canceled. Inspect the output path before retrying; use a fresh destination.\n")
        print(json.dumps(result["metrics"], indent=2))
        print(f"Artifacts: {args.output.resolve()}")
    elif args.command == "history":
        from . import history as local_history
        try:
            root = args.data_dir.resolve(strict=True)
            if args.run and not args.recording:
                raise ValueError("A run requires --recording")
            if not args.recording:
                result = {"recordings": local_history.entries(root), "limit": local_history.MAX_ENTRIES}
            else:
                folder = local_history.child(root, args.recording)
                source, state = local_history.check_source(folder)
                if source.get('id') != args.recording:
                    raise ValueError("Recording identity mismatch")
                if args.run:
                    report, params, _ = local_history.check_run(local_history.child(folder, args.run), folder)
                    if report.get('id') != args.run or params.get('video_id') != args.recording:
                        raise ValueError("Run identity mismatch")
                    result = {"source": source, "report": report, "parameters": params}
                else:
                    result = {"source": source, "state": state, "runs": [
                        {"id": rid, "state": local_history.classify_run(local_history.child(folder, rid), folder)}
                        for rid in local_history.entries(folder)]}
            print(json.dumps(result, indent=2, allow_nan=False))
        except (OSError, ValueError, KeyError, TypeError, NotImplementedError) as error:
            parser.error(str(error))
    else:
        from .anomaly import train_reference
        from .publication import write_new

        if len(args.csvs) < 15:
            parser.error(
                "Provide at least 15 independent same-setup healthy recordings, not windows from a single recording."
            )
        if args.output.exists() or args.output.is_symlink():
            parser.error("Reference output exists; choose a fresh output path.")
        try:
            records = [_reference_trace(p, args.fps) for p in args.csvs]
            split = max(10, int(len(records) * 0.7))
            model = train_reference(records[:split], records[split:], args.fps, args.scope)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            write_new(args.output, json.dumps(model, indent=2, allow_nan=False).encode("utf-8"))
        except (OSError, ValueError, KeyError) as error:
            parser.error(str(error))
        print(args.output)


if __name__ == "__main__":
    main()
