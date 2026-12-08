"""Run one local encode or decode operation in a fresh process for run_public.py."""

import importlib.util
import os
import signal
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

from stream import pack, unpack


CPU_TIMER_EXIT = 124


def load_codec(path):
    spec = importlib.util.spec_from_file_location("project_codec", path)
    module = importlib.util.module_from_spec(spec)
    source = Path(path).read_text(encoding="utf-8")
    exec(compile(source, str(path), "exec"), module.__dict__)
    return module


def timed_call(function, args, timing_path, remaining_ns=None):
    if timing_path is None:
        return function(*args)
    timing_path.write_text("running", encoding="ascii")
    use_cpu_timer = remaining_ns is not None and hasattr(signal, "ITIMER_PROF")
    start = None

    def interrupt_if_over_budget(signum, frame):
        if start is not None:
            elapsed_ns = time.process_time_ns() - start
            if elapsed_ns > remaining_ns:
                timing_path.write_text(str(elapsed_ns), encoding="ascii")
                os._exit(CPU_TIMER_EXIT)

    if use_cpu_timer:
        signal.signal(signal.SIGPROF, interrupt_if_over_budget)
        # The repeating check handles early/coarse timer delivery. The measured
        # process CPU clock decides whether the strict threshold was crossed.
        delay_s = max(0.000001, remaining_ns / 1_000_000_000)
        signal.setitimer(signal.ITIMER_PROF, delay_s, 0.01)
    start = time.process_time_ns()
    try:
        return function(*args)
    finally:
        elapsed = time.process_time_ns() - start
        start = None
        if use_cpu_timer:
            signal.setitimer(signal.ITIMER_PROF, 0)
        timing_path.write_text(str(elapsed), encoding="ascii")


def encode(codec, image_path, mode, container_path, timing_path=None, remaining_ns=None):
    with Image.open(image_path) as source:
        rgb = np.array(source.convert("RGB"), dtype=np.uint8)
    output = timed_call(codec.encode, (rgb, mode), timing_path, remaining_ns)
    if not isinstance(output, tuple) or len(output) != 2:
        raise ValueError("encode() must return a (bytes, dict) tuple.")
    container = pack(*output)
    if len(container) > 64 * 1024**2:
        raise ValueError("Encoded container exceeds the 64 MiB limit.")
    Path(container_path).write_bytes(container)


def decode(codec, container_path, output_path, timing_path=None, remaining_ns=None):
    args = unpack(Path(container_path).read_bytes())
    rgb = timed_call(codec.decode, args, timing_path, remaining_ns)
    if not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("decode() must return an H x W x 3 uint8 NumPy array.")
    Image.fromarray(rgb).save(output_path)


if __name__ == "__main__":
    argv = sys.argv[1:]
    remaining_ns = None
    if argv[:1] == ["--cpu-budget-ns"]:
        remaining_ns = int(argv[1])
        argv = argv[2:]
    operation, source, timing, *args = argv
    module = load_codec(source)
    if operation == "encode":
        encode(module, *args, timing_path=Path(timing), remaining_ns=remaining_ns)
    elif operation == "decode":
        decode(module, *args, timing_path=Path(timing), remaining_ns=remaining_ns)
    else:
        sys.exit("Use run_public.py to launch the public test.")
