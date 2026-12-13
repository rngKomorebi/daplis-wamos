#!/usr/bin/env python3
"""Combine all worker *_senpop_numbers.npy outputs, plot, and pickle.

Loads every <worker_id>_senpop_numbers.npy from <data_path>/senpop_data/,
combines the per-pixel count rates (weighted by files-per-worker), then saves:

    <data_path>/senpop_data/senpop_combined.png       — sensor population plot
    <data_path>/senpop_data/senpop_combined_fig.pkl   — pickled Figure (re-open with pickle.load)
    <data_path>/senpop_data/senpop_combined_data.pkl  — pickled data dict
        keys: "average_rate" (np.ndarray, shape 256),
              "timestamps"   (np.ndarray, shape 256, summed across workers),
              "n_files"      (int, total .dat files processed)
"""

import argparse
import glob
import pickle
import sys
import time
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

matplotlib.use("Agg")


def _chunk_sizes(n_files: int, num_of_chunks: int) -> np.ndarray:
    """Return the number of files assigned to each worker (mirrors np.array_split)."""
    base, remainder = divmod(n_files, num_of_chunks)
    return np.array([base + (1 if i < remainder else 0) for i in range(num_of_chunks)])


def combine_and_plot(
    data_path: str,
    num_of_chunks: int,
    y_scale: str = "linear",
    expected_count: int = 0,
) -> None:
    data_path = Path(data_path).resolve()
    senpop_dir = data_path / "senpop_data"

    # --- Count .dat files to reconstruct per-worker weights ---
    dat_files = sorted(glob.glob(str(data_path / "*.dat")))
    n_files = len(dat_files)
    if n_files == 0:
        print(f"ERROR: No .dat files found in {data_path}")
        sys.exit(1)

    sizes = _chunk_sizes(n_files, num_of_chunks)

    # --- Poll until all expected npy files appear (Lustre/GPFS lag guard) ---
    if expected_count > 0:
        max_wait = 7200
        poll_interval = 30
        elapsed = 0
        while True:
            found = len(list(senpop_dir.glob("*_senpop_numbers.npy")))
            if found >= expected_count:
                print(f"All {expected_count} worker files present. Proceeding...")
                break
            if elapsed >= max_wait:
                print(
                    f"ERROR: Timed out after {max_wait}s waiting for "
                    f"{expected_count} files (found {found})."
                )
                sys.exit(1)
            print(
                f"Waiting: {found}/{expected_count} files present "
                f"({elapsed}s elapsed, timeout {max_wait}s)..."
            )
            time.sleep(poll_interval)
            elapsed += poll_interval

    npy_files = sorted(senpop_dir.glob("*_senpop_numbers.npy"))
    if not npy_files:
        print(f"ERROR: No *_senpop_numbers.npy files found in {senpop_dir}")
        sys.exit(1)

    print(f"Found {len(npy_files)} worker files to combine")

    # --- Combine ---
    # combined_rate = sum(rate_i * n_i) / n_files  (correct weighted average)
    # combined_ts   = sum(ts_i)                     (total counts per pixel)
    combined_ts = None
    rate_weighted_sum = None

    for fpath in npy_files:
        stem = fpath.stem  # e.g. "42_senpop_numbers"
        worker_id = int(stem.split("_")[0])
        n_i = sizes[worker_id]

        data = np.load(fpath, allow_pickle=True).item()
        ts = np.asarray(data["timestamps"], dtype=np.float64)
        rate = np.asarray(data["average_rate"], dtype=np.float64)

        if combined_ts is None:
            combined_ts = ts.copy()
            rate_weighted_sum = rate * n_i
        else:
            combined_ts += ts
            rate_weighted_sum += rate * n_i

    combined_rate = rate_weighted_sum / n_files
    n_pixels = len(combined_rate)

    print(
        f"Combined {len(npy_files)} workers | {n_files} .dat files | {n_pixels} pixels"
    )

    # --- Plot ---
    pixels = np.arange(n_pixels)

    fig, ax = plt.subplots(figsize=(14, 4))
    ax.plot(pixels, combined_rate, "o-", markersize=2, linewidth=0.8, color="steelblue")
    ax.set_xlabel("Pixel")
    ax.set_ylabel("Average count rate (events/s)")
    ax.set_title(f"Sensor population — {data_path.name}  ({n_files} files)")
    ax.set_yscale(y_scale)
    ax.set_xlim(-1, n_pixels)
    fig.tight_layout()

    # --- Save outputs ---
    out_png = senpop_dir / "senpop_combined.png"
    out_fig_pkl = senpop_dir / "senpop_combined_fig.pkl"
    out_data_pkl = senpop_dir / "senpop_combined_data.pkl"

    fig.savefig(out_png, dpi=150, bbox_inches="tight")

    with open(out_fig_pkl, "wb") as f:
        pickle.dump(fig, f, protocol=2)

    combined_data = {
        "average_rate": combined_rate,
        "timestamps": combined_ts,
        "n_files": n_files,
    }
    with open(out_data_pkl, "wb") as f:
        pickle.dump(combined_data, f, protocol=2)

    plt.close(fig)

    print("=" * 60)
    print("SENPOP COMBINE COMPLETE")
    print("=" * 60)
    print(f"  PNG:      {out_png}")
    print(f"  Fig pkl:  {out_fig_pkl}")
    print(f"  Data pkl: {out_data_pkl}")
    print("=" * 60)
    print("\nLoad the data pkl on your laptop:")
    print("  import pickle")
    print(f"  with open('senpop_combined_data.pkl', 'rb') as f:")
    print("      d = pickle.load(f)")
    print("  # d['average_rate'], d['timestamps'], d['n_files']")
    print("\nRe-open the figure:")
    print("  import pickle, matplotlib.pyplot as plt")
    print(f"  with open('senpop_combined_fig.pkl', 'rb') as f:")
    print("      fig = pickle.load(f)")
    print("  plt.show()")
    print("=" * 60)


CONFIG_SECTION = "senpop"


# ============================================================================
# WAMOS PLATFORM HANDSHAKE
# ============================================================================
# Every wamos script is self-contained: it carries its own copy of these
# helpers so the master app can ship a single .py plus config.json to a node.
#
#   WORKER_ID          — index of this worker (0-based)
#   NUM_WORKERS        — total number of workers in this step
#   LOCAL_OUTPUT_PATH  — per-job folder the platform watches for telemetry
#   GLOBAL_OUTPUT_PATH — shared batch folder consumed by the next step
#
# Everything else comes from config.json in the current working directory,
# which is also where the data folder and params live.
# ============================================================================

import json as _json
import os as _os
import shutil as _shutil
import sys as _sys
from pathlib import Path as _Path


def _load_config(script_dir):
    """Read config.json from the script's execution directory."""
    cfg_path = _os.path.join(script_dir, "config.json")
    if not _os.path.exists(cfg_path):
        print(f"CRITICAL ERROR: Configuration file not found at {cfg_path}")
        _sys.exit(1)
    with open(cfg_path, "r") as fh:
        return _json.load(fh)


def _cfg(config, key, default=None, section=CONFIG_SECTION):
    """Resolve a config key.

    Look-up order — the step's own section, then ``common``, then the top
    level. The top-level fallback keeps flat (unsectioned) config.json files
    working unchanged.
    """
    for scope in (config.get(section), config.get("common"), config):
        if isinstance(scope, dict) and key in scope:
            return scope[key]
    return default


def _parse_range(s):
    """'0-255' -> [0..255];  '22,23,24' -> [22, 23, 24];  list -> list."""
    if isinstance(s, (list, tuple)):
        return [int(x) for x in s]
    s = str(s)
    if "," in s:
        return [int(x.strip()) for x in s.split(",")]
    start, end = s.split("-")
    return list(range(int(start), int(end) + 1))


def _to_bool(v):
    if isinstance(v, bool):
        return v
    return str(v).strip().lower() in ("true", "1", "yes", "on")


def _pixel_dirname(config):
    """Rebuild the '<L0>-<L1>x<R0>-<R1>' folder name written by step 1."""
    left = _parse_range(_cfg(config, "pixels_left"))
    right = _parse_range(_cfg(config, "pixels_right"))
    return f"{left[0]}-{left[-1]}x{right[0]}-{right[-1]}"


def _data_root(config):
    """Absolute root the data folder sits under.

    Data paths never resolve against the execution directory: a bare
    ``data_folder`` hangs off this root, an absolute one is used verbatim.
    """
    return _cfg(config, "base_dir", "/home/kulkoser")


def _histogram_dir(config):
    """<base_dir>/<data_folder>/histogram_data/<pixel range>."""
    data_folder = _cfg(config, "data_folder") or _cfg(config, "data_path")
    if not data_folder:
        raise KeyError("config.json must contain 'data_folder' or 'data_path'")
    return _os.path.join(
        _data_root(config),
        data_folder,
        "histogram_data",
        _pixel_dirname(config),
    )


def _route_outputs(sources, local_dir=None, global_dir=None, global_subdir=""):
    """Copy finished artefacts to the platform's local and global folders.

    The canonical copy always stays in the legacy data folder; these are the
    extra copies the DAPLIS UI and the next pipeline step read.
    """
    sources = [_Path(s) for s in sources if s is not None and _Path(s).exists()]
    if not sources:
        return
    if local_dir:
        _Path(local_dir).mkdir(parents=True, exist_ok=True)
        for src in sources:
            _shutil.copy2(src, _Path(local_dir) / src.name)
    if global_dir:
        target = _Path(global_dir)
        if global_subdir:
            target = target / global_subdir
        target.mkdir(parents=True, exist_ok=True)
        for src in sources:
            _shutil.copy2(src, target / src.name)


def _platform_env():
    """Read the four platform environment variables."""
    return {
        "worker_id": int(_os.environ.get("WORKER_ID", 0)),
        "num_of_chunks": int(_os.environ.get("NUM_WORKERS", 1)),
        "local_dir": _os.environ.get("LOCAL_OUTPUT_PATH", None),
        "global_dir": _os.environ.get("GLOBAL_OUTPUT_PATH", None),
        "script_dir": _os.getcwd(),
    }


if __name__ == "__main__":
    # Reduce step: the platform runs this as a single job, so the number of
    # builder workers cannot come from NUM_WORKERS. Take it from config if
    # given, otherwise infer it from the files the builders actually wrote.
    env = _platform_env()
    # Single job: with a fan-out, every extra worker would redo the
    # whole merge and race to write the same output file.
    if env["worker_id"] != 0:
        print(f"Worker {env['worker_id']}: senpop combine is a single job. Exiting.")
        _sys.exit(0)
    config = _load_config(env["script_dir"])

    data_folder = _cfg(config, "data_folder") or _cfg(config, "data_path")
    if not data_folder:
        print("CRITICAL ERROR: config.json must contain 'data_folder'")
        _sys.exit(1)
    data_path = _os.path.join(_data_root(config), data_folder)

    senpop_dir = _Path(data_path) / "senpop_data"
    found = sorted(senpop_dir.glob("*_senpop_numbers.npy"))

    num_of_chunks = _cfg(config, "num_of_chunks", None)
    if num_of_chunks is None:
        if not found:
            print(f"ERROR: no *_senpop_numbers.npy files in {senpop_dir}")
            print("       Run worker_senpop_builder.py first.")
            _sys.exit(1)
        # Worker ids are 0-based and dense, so the highest id + 1 is the
        # builder's NUM_WORKERS — this reproduces the np.array_split weights.
        num_of_chunks = max(int(p.stem.split("_")[0]) for p in found) + 1
        print(f"Inferred num_of_chunks={num_of_chunks} from {len(found)} files")
    num_of_chunks = int(num_of_chunks)

    print("=" * 70)
    print("DAPLIS: SENSOR POPULATION COMBINER")
    print("=" * 70)
    print(f"Data:    {data_path}")
    print(f"Workers: {num_of_chunks}")
    print("=" * 70)

    combine_and_plot(
        data_path=data_path,
        num_of_chunks=num_of_chunks,
        y_scale=_cfg(config, "y_scale", "linear"),
        expected_count=int(_cfg(config, "expected_count", 0)),
    )

    _route_outputs(
        [
            senpop_dir / "senpop_combined.png",
            senpop_dir / "senpop_combined_fig.pkl",
            senpop_dir / "senpop_combined_data.pkl",
        ],
        env["local_dir"],
        env["global_dir"],
        "senpop_data",
    )
