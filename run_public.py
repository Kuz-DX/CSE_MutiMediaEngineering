"""Evaluate Compact and Fidelity on the supplied RGB PNGs and save every result."""

import argparse
import csv
import os
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from metrics import MODES, measure, score_mode
from policy import validate_source
from public_worker import CPU_TIMER_EXIT, decode, encode, load_codec


ROOT = Path(__file__).resolve().parent
REFERENCE = ROOT / "baseline" / "codec.py"
STUDENT = ROOT / "codec.py"
PUBLIC = ROOT / "data" / "public"
SECOND_NS = 1_000_000_000
PROJECT_LIMIT_NS = 120 * SECOND_NS
WALL_WATCHDOG = 180
MEASURES = ("total_bytes", "bpp", "compression_ratio", "mse", "psnr_db")
DETAIL_FIELDS = ("image", "mode", "status", "error", "encode_cpu_s", "decode_cpu_s",
                 "mode_cpu_s_so_far", "combined_cpu_s_so_far", "baseline_bytes", "baseline_psnr_db", *MEASURES,
                 "bytes_difference", "size_ratio", "saving_pct", "raw_delta_psnr_db",
                 "delta_psnr_db", "quality_penalty", "size_penalty", "rd_score_25", "score_25")


class ProjectTimeLimit(ValueError):
    """The measured CPU time for both modes exceeded the shared budget."""


class WorkerWatchdog(ValueError):
    """The wall watchdog interrupted a codec call with unknown final CPU time."""


class PublicEnvironmentError(RuntimeError):
    """The local worker could not run normally outside the submitted codec."""


def worker(operation, arguments, codec_path, elapsed, remaining_ns=None):
    environment = os.environ.copy()
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        environment[key] = "1"
    with tempfile.TemporaryDirectory(prefix="me-timing-") as scratch:
        timing = Path(scratch) / "cpu_ns"
        try:
            budget = [] if remaining_ns is None else ["--cpu-budget-ns", str(remaining_ns)]
            completed = subprocess.run(
                [sys.executable, "-B", str(ROOT / "public_worker.py"), *budget, operation,
                 str(codec_path), str(timing), *map(str, arguments)], timeout=WALL_WATCHDOG,
                env=environment, stderr=subprocess.PIPE, text=True, errors="replace",
            )
        except subprocess.TimeoutExpired as exc:
            state = timing.read_text(encoding="ascii") if timing.exists() else ""
            if state == "running":
                raise WorkerWatchdog(f"{operation}: {WALL_WATCHDOG} s wall watchdog interrupted "
                                     "the codec; CPU time for the interrupted call is unavailable.") from exc
            raise PublicEnvironmentError(f"{operation}: worker watchdog expired outside the codec.") from exc
        finally:
            if timing.exists():
                value = timing.read_text(encoding="ascii")
                if value.isdecimal():
                    elapsed[operation] = int(value)
    if completed.returncode == CPU_TIMER_EXIT and operation in elapsed and remaining_ns is not None:
        check_budget({operation: elapsed[operation]}, remaining_ns)
    if completed.returncode:
        lines = completed.stderr.rstrip().splitlines()
        detail = lines[-1] if lines else f"process exited with status {completed.returncode}"
        raise ValueError(f"{operation}: {detail}")
    if operation not in elapsed:
        raise ValueError(f"{operation}: worker did not return CPU timing.")


def images_in(folder):
    images = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() == ".png")
    if not images or len({p.stem.casefold() for p in images}) != len(images):
        raise ValueError("Supply one or more PNGs with distinct file stems.")
    return images


def check_budget(elapsed, remaining_ns):
    if remaining_ns is not None and sum(elapsed.values()) > remaining_ns:
        raise ProjectTimeLimit("The combined Compact and Fidelity encode + decode CPU time exceeded the shared budget.")


def evaluate(image, original, mode, destination, reference_codec=None, codec_path=STUDENT,
             elapsed=None, remaining_ns=None):
    """Measure the saved container and pixels, and record only the CPU inside codec calls."""
    stream = destination / "streams" / mode / f"{image.stem}.bin"
    reconstruction = destination / "reconstructions" / mode / image.name
    stream.parent.mkdir(exist_ok=True, parents=True)
    reconstruction.parent.mkdir(exist_ok=True, parents=True)
    if reference_codec is None:
        elapsed = {} if elapsed is None else elapsed
        for operation, arguments in (("encode", (image, mode, stream)), ("decode", (stream, reconstruction))):
            try:
                call_remaining = None if remaining_ns is None else remaining_ns - sum(elapsed.values())
                worker(operation, arguments, codec_path, elapsed, call_remaining)
            finally:
                check_budget(elapsed, remaining_ns)
    else:
        encode(reference_codec, image, mode, stream)
        decode(reference_codec, stream, reconstruction)
    with Image.open(reconstruction) as restored:
        return measure(original, np.array(restored), stream.stat().st_size)


def write_csv(path, rows, fields):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fields)
        writer.writeheader()
        writer.writerows(rows)


def collect_rows(images, target, run, temp, limit_ns=PROJECT_LIMIT_NS):
    baseline = load_codec(REFERENCE)
    candidate = REFERENCE if target == "baseline" else STUDENT
    spent = dict.fromkeys(MODES, 0)
    combined_ns = 0
    stop_status = ""
    stop_reason = ""
    rows = []
    for image in images:
        print(f"  {image.name}", flush=True)
        with Image.open(image) as source:
            original = np.array(source.convert("RGB"))
        anchor = evaluate(image, original, "compact", temp, baseline)
        for mode in MODES:
            row = {"image": image.name, "mode": mode, "status": "OK", "error": "",
                   "baseline_bytes": anchor["total_bytes"], "baseline_psnr_db": anchor["psnr_db"]}
            point = None
            elapsed = {}
            if stop_status:
                row.update(status="SKIPPED_" + stop_status, error=stop_reason)
            else:
                try:
                    remaining = None if limit_ns is None else limit_ns - combined_ns
                    point = evaluate(image, original, mode, run, codec_path=candidate,
                                     elapsed=elapsed, remaining_ns=remaining)
                except PublicEnvironmentError:
                    raise
                except (ProjectTimeLimit, WorkerWatchdog) as exc:
                    stop_status = "TIME_LIMIT" if isinstance(exc, ProjectTimeLimit) else "WATCHDOG"
                    stop_reason = str(exc)
                    row.update(status=stop_status, error=stop_reason)
                except (ValueError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
                    row.update(status="FAILED", error=str(exc))
                if row["error"]:
                    print(f"    {mode}: {row['error']}", file=sys.stderr)
            for operation, ns in elapsed.items():
                row[operation + "_cpu_s"] = ns / SECOND_NS
            case_ns = sum(elapsed.values())
            combined_ns += case_ns
            spent[mode] += case_ns
            row["mode_cpu_s_so_far"] = spent[mode] / SECOND_NS
            row["combined_cpu_s_so_far"] = combined_ns / SECOND_NS
            if point is not None:
                row.update(point)
                row["bytes_difference"] = point["total_bytes"] - anchor["total_bytes"]
                row["raw_delta_psnr_db"] = (0.0 if point["psnr_db"] == anchor["psnr_db"]
                                             else point["psnr_db"] - anchor["psnr_db"])
            row.update(score_mode(mode, point, anchor))
            row["rd_score_25"] = row["score_25"] if row["status"] in ("OK", "FAILED") else ""
            rows.append(row)
    if stop_status:
        for row in rows:
            row["score_25"] = ""
    return rows


def summarize(rows):
    results = []
    stop = next((r for r in rows if r["status"] in ("TIME_LIMIT", "WATCHDOG")), None)
    for mode in MODES:
        selected = [r for r in rows if r["mode"] == mode]
        valid = [r for r in selected if r["status"] == "OK"]
        if stop:
            status, score = "DIAGNOSTIC", ""
        else:
            status = "OK" if len(valid) == len(selected) else "PARTIAL" if valid else "MISSING"
            score = statistics.mean(r["score_25"] for r in selected)
        result = {"mode": mode, "valid": len(valid), "expected": len(selected),
                  "status": status, "cpu_s": selected[-1]["mode_cpu_s_so_far"], "error": "",
                  "rd_mean_valid_25": statistics.mean(r["rd_score_25"] for r in valid) if valid else "",
                  "score_25": score, "total_50": ""}
        for key in ("total_bytes", "bpp", "compression_ratio", "psnr_db"):
            result["mean_" + key] = statistics.mean(r[key] for r in valid) if valid else ""
        results.append(result)
    statuses = {r["status"] for r in results}
    if stop:
        overall = stop["status"]
    elif "MISSING" in statuses:
        overall = "INCOMPLETE"
    else:
        overall = "OK" if statuses == {"OK"} else "PARTIAL"
    total = {"mode": "ALL", "valid": sum(r["valid"] for r in results), "expected": len(rows),
             "score_25": "", "status": overall, "cpu_s": rows[-1]["combined_cpu_s_so_far"],
             "error": stop["error"] if stop else "",
             "total_50": sum(r["score_25"] for r in results) if overall in ("OK", "PARTIAL") else ""}
    results.append(total)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--codec", choices=("student", "baseline"), default="student")
    parser.add_argument("--data", type=Path, default=PUBLIC,
                        help="PNG directory. Both modes share 120 CPU seconds on the default 10-image set.")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "runs")
    args = parser.parse_args()
    images = images_in(args.data)
    if args.codec == "student":
        validate_source(STUDENT.read_bytes())
    args.output_dir.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix=f"{args.codec}_", dir=args.output_dir))
    print(f"Public {args.codec} evaluation: {run}", flush=True)
    limit = PROJECT_LIMIT_NS if args.data.resolve() == PUBLIC.resolve() else None
    if limit is None:
        print("Custom images: reporting codec CPU times without the 10-image aggregate budget.")
    with tempfile.TemporaryDirectory(prefix="me-reference-") as temp:
        rows = collect_rows(images, args.codec, run, Path(temp), limit)
    write_csv(run / "detailed.csv", rows, DETAIL_FIELDS)
    summary = summarize(rows)
    write_csv(run / "summary.csv", summary, tuple(summary[0]))
    for row in summary[:-1]:
        score = f"{row['score_25']:.2f}/25" if row["score_25"] != "" else "diagnostic only"
        print(f"{row['mode']}: {score} ({row['valid']}/{row['expected']} valid, "
              f"measured CPU {row['cpu_s']:.3f} s, {row['status']})")
    overall = summary[-1]
    print(f"Compact + Fidelity measured CPU: {overall['cpu_s']:.3f} s"
          + (f" (shared limit {limit / SECOND_NS:g} s)." if limit is not None else "."))
    if overall["status"] == "INCOMPLETE":
        print("INCOMPLETE: a required mode produced no valid reconstruction. No public total.")
    elif overall["status"] in ("TIME_LIMIT", "WATCHDOG"):
        print(f"{overall['status']}: {overall['error']} No public total.")
    else:
        print(f"{overall['status']}: public practice total {overall['total_50']:.2f}/50 "
              f"({overall['valid']}/{overall['expected']} valid)")
    print(f"Scores, per-image measurements, streams and reconstructed images: {run}")
    return 0 if overall["status"] == "OK" else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, PublicEnvironmentError) as error:
        sys.exit(f"Public test failed: {error}")
