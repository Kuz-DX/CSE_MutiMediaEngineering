"""Validate the three submission files and test the codec before creating a ZIP."""

import argparse
import hashlib
import os
import re
import subprocess
import sys
import tempfile
import zipfile
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image

from metrics import MODES
from policy import MAX_SOURCE_BYTES, validate_source
from run_public import PROJECT_LIMIT_NS, PUBLIC, SECOND_NS, evaluate
from submission_format import parse_info


ROOT = Path(__file__).resolve().parent
LIMITS = {"codec.py": MAX_SOURCE_BYTES, "report.pdf": 32 * 1024**2,
          "submission_info.json": 8192}


def read_files():
    files = {}
    for name, limit in LIMITS.items():
        path = ROOT / name
        if not 0 < path.stat().st_size <= limit:
            raise ValueError(f"{name}: permitted size is 1 to {limit:,} bytes.")
        files[name] = path.read_bytes()
    validate_source(files["codec.py"])
    report = files["report.pdf"]
    if not report.startswith(b"%PDF-") or b"%%EOF" not in report[-2048:]:
        raise ValueError("Export a complete PDF and save it as report.pdf.")
    return files, parse_info(files["submission_info.json"])


def public_test_images():
    """Require the exact named and hashed release PNGs for the submission preflight."""
    manifest = PUBLIC.parent / "public_SHA256SUMS.txt"
    checksums = {}
    for line in manifest.read_text(encoding="utf-8").splitlines():
        match = re.fullmatch(r"([0-9a-f]{64})  public/([A-Za-z0-9_]+\.png)", line)
        if match is None or match[2] in checksums:
            raise ValueError("Invalid public image manifest. Restore data/ from the starter ZIP.")
        checksums[match[2]] = match[1]
    if len(checksums) != 10:
        raise ValueError("Expected 10 entries in the public image manifest. Restore data/ from the starter ZIP.")
    present = {p.name for p in PUBLIC.iterdir() if p.is_file() and p.suffix.lower() == ".png"}
    missing = sorted(checksums.keys() - present)
    extra = sorted(present - checksums.keys())
    if missing or extra:
        problems = []
        if missing:
            problems.append("missing " + ", ".join(missing))
        if extra:
            problems.append("unexpected " + ", ".join(extra))
        raise ValueError("Public PNGs differ from the release (" + "; ".join(problems)
                         + "). Restore data/public/ from the starter ZIP.")
    paths = [PUBLIC / name for name in checksums]
    for path in paths:
        if hashlib.sha256(path.read_bytes()).hexdigest() != checksums[path.name]:
            raise ValueError(f"Public PNG checksum mismatch: {path.name}. Restore it from the starter ZIP.")
    return paths


def test_codec(source):
    """Test the exact source bytes to be archived and require both modes on every image."""
    with tempfile.TemporaryDirectory(prefix="me-submission-check-") as name:
        scratch = Path(name)
        source_path = scratch / "candidate.py"
        source_path.write_bytes(source)
        tiny = scratch / "odd_size_check.png"
        rgb = np.random.default_rng(17).integers(256, size=(9, 13, 3), dtype=np.uint8)
        Image.fromarray(rgb).save(tiny)
        cases = [tiny, *public_test_images()]
        print(f"Checking {len(cases)} images in both required modes...", flush=True)
        measured = dict.fromkeys(MODES, 0)
        for image in cases:
            with Image.open(image) as original:
                rgb = np.array(original.convert("RGB"))
            for mode in MODES:
                try:
                    elapsed = {}
                    evaluate(image, rgb, mode, scratch, codec_path=source_path, elapsed=elapsed)
                    if image != tiny:
                        measured[mode] += sum(elapsed.values())
                except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
                    raise ValueError(f"{image.name} / {mode} failed: {error}") from error
        for mode in MODES:
            seconds = measured[mode] / SECOND_NS
            print(f"{mode}: {seconds:.3f} s of measured codec CPU on 10 public images.")
        combined_ns = sum(measured.values())
        print(f"Compact + Fidelity: {combined_ns / SECOND_NS:.3f} s measured CPU "
              f"(shared limit {PROJECT_LIMIT_NS / SECOND_NS:g} s).")
        if combined_ns > PROJECT_LIMIT_NS:
            print("Warning: the combined public CPU time exceeded the shared limit on this "
                  "computer. Packaging will continue. The instructor measures the official "
                  "time on the grading computer.", file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "submissions")
    options = parser.parse_args()
    files, info = read_files()
    test_codec(files["codec.py"])
    slug = re.sub(r"[^A-Za-z0-9_-]", "_", info["student_id"])[:80]
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    options.output_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=options.output_dir) as scratch:
        draft = Path(scratch) / "submission.zip"
        with zipfile.ZipFile(draft, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for name, content in files.items():
                archive.writestr(name, content)
        if draft.stat().st_size > 40 * 1024**2:
            raise ValueError("The submission ZIP exceeds 40 MiB.")
        # A unique temporary directory also supplies a collision-resistant suffix.
        # os.replace publishes the closed archive atomically on the same filesystem.
        token = Path(scratch).name
        path = options.output_dir / f"submission_{slug}_{stamp}_{token}.zip"
        os.replace(draft, path)
    print(f"Ready to submit: {path}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        sys.exit(f"Cannot create submission: {error}")
