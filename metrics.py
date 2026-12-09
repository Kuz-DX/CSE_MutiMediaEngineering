"""Rate and distortion measures shared by the public evaluator and private grader."""

import math

import numpy as np


MODES = ("compact", "fidelity")
PSNR_CEILING = 60.0
BASELINE_PER_MODE = 17.5
MAX_PER_MODE = 25.0
MAX_BONUS = MAX_PER_MODE - BASELINE_PER_MODE
COMPACT_DB_TOLERANCE = 1.0
FIDELITY_EXTRA_SIZE = 0.10


def measure(original, reconstruction, container_bytes_count):
    """Compare two H x W x 3 uint8 images; charge for the entire saved container."""
    if not isinstance(original, np.ndarray) or original.dtype != np.uint8:
        raise ValueError("The reference must be a uint8 RGB array.")
    if original.ndim != 3 or original.shape[2] != 3 or not original.size:
        raise ValueError("The reference must have nonempty H x W x 3 dimensions.")
    if (not isinstance(reconstruction, np.ndarray)
            or reconstruction.dtype != np.uint8
            or reconstruction.shape != original.shape):
        raise ValueError("The reconstruction must match the original RGB shape and uint8 type.")
    if type(container_bytes_count) is not int or container_bytes_count <= 0:
        raise ValueError("A complete container must have a positive integer byte count.")

    difference = original.astype(np.float64) - reconstruction
    mse = float(np.mean(difference * difference))
    psnr = math.inf if mse == 0.0 else 10.0 * math.log10(255.0 ** 2 / mse)
    pixel_count = original.shape[0] * original.shape[1]
    return {
        "total_bytes": container_bytes_count,
        "bpp": 8.0 * container_bytes_count / pixel_count,
        "compression_ratio": 3.0 * pixel_count / container_bytes_count,
        "mse": mse,
        "psnr_db": psnr,
    }


def score_mode(mode, point, reference):
    """Score one named output for one image against its shared scale-1 JPEG reference.

    Size ratios use complete saved byte counts. Measured PSNR is preserved in
    measure(); capping each PSNR at 60 dB here makes exact reconstruction finite
    for scoring. A failed image/mode stays in the denominator with zero points.
    """
    if mode not in MODES:
        raise ValueError(f"Unknown mode {mode!r}; expected one of {MODES}.")
    if point is None:
        return {
            "size_ratio": None, "saving_pct": None, "delta_psnr_db": None,
            "quality_penalty": None, "size_penalty": None, "score_25": 0.0,
        }

    size_ratio = point["total_bytes"] / reference["total_bytes"]
    saving = 1.0 - size_ratio
    delta = min(PSNR_CEILING, point["psnr_db"]) - min(PSNR_CEILING, reference["psnr_db"])
    quality_penalty = 0.0
    size_penalty = 0.0
    if mode == "compact":
        bonus = min(MAX_BONUS, 10.0 * saving)
        quality_penalty = 5.0 * max(0.0, -delta - COMPACT_DB_TOLERANCE)
    else:
        bonus = min(MAX_BONUS, 1.25 * delta)
        size_penalty = 25.0 * max(0.0, size_ratio - (1.0 + FIDELITY_EXTRA_SIZE))

    points = BASELINE_PER_MODE + bonus - quality_penalty - size_penalty
    return {
        "size_ratio": size_ratio,
        "saving_pct": 100.0 * saving,
        "delta_psnr_db": delta,
        "quality_penalty": quality_penalty,
        "size_penalty": size_penalty,
        "score_25": max(0.0, min(MAX_PER_MODE, points)),
    }
