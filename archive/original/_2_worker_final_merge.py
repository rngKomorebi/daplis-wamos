#!/usr/bin/env python3
"""
Final Histogram Merge - Runs on Cluster
========================================

Automatically merges all histograms_*.npy files
into single final_histograms.npz file.

This runs on the cluster AFTER all worker jobs complete.
"""

import argparse
import os
import sys
import time
from glob import glob

import numpy as np


def merge_on_cluster(histogram_path, expected_count=0):
    """
    Final merge on cluster - combines all histograms_*.npy files written by
    step-1 workers into a single final_histograms.npz.

    Parameters
    ----------
    histogram_path : str
        Pixel-range directory (e.g. histogram_data/0-255x0-255) containing
        histograms_*.npy files written by step-1 workers.
    expected_count : int
        If > 0, poll until this many .npy files are present (handles filesystem sync delay).
    """
    print("=" * 70)
    print("FINAL HISTOGRAM MERGE ON CLUSTER")
    print("=" * 70)

    os.chdir(histogram_path)

    # Poll until all expected worker output files appear on the filesystem.
    # This guards against Lustre/GPFS metadata sync lag after worker jobs finish.
    if expected_count > 0:
        max_wait = 7200  # 2 hours
        poll_interval = 30
        elapsed = 0
        while True:
            found = len(glob("histograms_*.npy"))
            if found >= expected_count:
                print(f"All {expected_count} files present. Proceeding...")
                break
            if elapsed >= max_wait:
                print(
                    f"ERROR: Timed out after {max_wait}s waiting for "
                    f"{expected_count} files (found {found})."
                )
                sys.exit(1)
            print(
                f"Waiting for files: {found}/{expected_count} present "
                f"({elapsed}s elapsed, timeout {max_wait}s)..."
            )
            time.sleep(poll_interval)
            elapsed += poll_interval

    # Find all merged histogram files
    histogram_files = sorted(glob("histograms_*.npy"))

    if len(histogram_files) == 0:
        print(
            f"ERROR: No histograms_*.npy files found in {histogram_path}"
        )
        sys.exit(1)

    print(f"Found {len(histogram_files)} histogram files to merge\n")

    # Load all histogram files
    print("Loading histogram files...")
    all_data = []
    bins = None

    for idx, file in enumerate(histogram_files):
        print(
            f"  Loading {file}... ({idx+1}/{len(histogram_files)})", end="\r"
        )
        data = np.load(file, allow_pickle=True).item()
        all_data.append(data)

        # Extract bins from first file
        if bins is None:
            first_pair = list(data.keys())[0]
            bins = data[first_pair]["bins"]
            print(
                f"\n  Bins: {len(bins)-1} bins from {bins[0]:.0f} to {bins[-1]:.0f} ps"
            )

    print(f"\n✓ Loaded {len(histogram_files)} files")

    # Combine all pixel pairs
    print("\nCombining pixel pairs...")
    combined_data = {}

    for data in all_data:
        for pair, hist_data in data.items():
            if pair not in combined_data:
                combined_data[pair] = {
                    "counts": hist_data["counts"].copy(),
                    "bins": hist_data["bins"].copy(),
                }
            else:
                # Duplicate pair (shouldn't happen), sum counts
                print(f"  Warning: Duplicate pair {pair}, summing counts")
                combined_data[pair]["counts"] += hist_data["counts"]

    print(f"✓ Combined {len(combined_data)} pixel pairs")

    # Filter out empty pairs
    print("\nFiltering pairs...")
    n_bins = len(bins) - 1
    filtered_data = {}
    n_empty = 0
    n_wrong_shape = 0

    for pair, hist_data in combined_data.items():
        counts = hist_data["counts"]

        # Check if empty or wrong shape
        if len(counts) == 0:
            n_empty += 1
            continue

        if len(counts) != n_bins:
            n_wrong_shape += 1
            print(
                f"  Warning: {pair} has {len(counts)} bins, expected {n_bins}"
            )
            continue

        if np.sum(counts) == 0:
            n_empty += 1
            continue

        # Valid pair
        filtered_data[pair] = hist_data

    print(f"✓ Kept {len(filtered_data)} non-empty pairs")
    if n_empty > 0:
        print(f"  Removed {n_empty} empty pairs")
    if n_wrong_shape > 0:
        print(f"  Removed {n_wrong_shape} wrong-shape pairs")

    # Create 2D array
    print("\nCreating 2D array...")
    pairs_sorted = sorted(filtered_data.keys())
    n_pairs = len(pairs_sorted)

    counts_2d = np.zeros((n_pairs, n_bins), dtype=np.int64)

    for i, pair in enumerate(pairs_sorted):
        counts_2d[i, :] = filtered_data[pair]["counts"]

    # Save in optimized format
    print("\nSaving final merged file...")

    output_subdir = os.path.join(histogram_path, "merged_histogram_data")
    os.makedirs(output_subdir, exist_ok=True)
    output_file = os.path.join(output_subdir, "final_histograms.npz")
    np.savez_compressed(
        output_file,
        bins=bins,
        counts=counts_2d,
        pair_labels=np.array(pairs_sorted, dtype=str),
    )

    file_size_mb = os.path.getsize(output_file) / 1024 / 1024
    total_counts = np.sum(counts_2d)

    print("\n" + "=" * 70)
    print("MERGE COMPLETE!")
    print("=" * 70)
    print(f"Output file: {os.path.abspath(output_file)}")
    print(f"File size: {file_size_mb:.2f} MB")
    print(f"Pixel pairs: {n_pairs}")
    print(f"Bins per pair: {n_bins}")
    print(f"Bin width: {bins[1] - bins[0]:.2f} ps")
    print(f"Total coincidences: {total_counts:,}")
    print("=" * 70)
    print("\nTo download and use:")
    print("  # Download this file to your laptop")
    print(f"  scp user@cluster:{os.path.abspath(output_file)} .")
    print("")
    print("  # Load in Python")
    print("  import numpy as np")
    print("  data = np.load('final_histograms.npz')")
    print("  bins = data['bins']")
    print("  counts = data['counts']")
    print("  pairs = data['pair_labels']")
    print("=" * 70)


CONFIG_SECTION = "final_merge"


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
    env = _platform_env()
    config = _load_config(env["script_dir"])

    histogram_path = _histogram_dir(config)
    expected_count = int(_cfg(config, "expected_count", 0))

    print("=" * 70)
    print("DAPLIS: FINAL MERGE — histograms_*.npy -> final_histograms.npz")
    print("=" * 70)
    print(f"Histogram path: {histogram_path}")
    print(f"Expected files: {expected_count or 'no polling'}")
    print("=" * 70)

    if not _os.path.exists(histogram_path):
        print(f"ERROR: Path does not exist: {histogram_path}")
        _sys.exit(1)

    merge_on_cluster(histogram_path, expected_count=expected_count)

    final_npz = _os.path.join(
        histogram_path, "merged_histogram_data", "final_histograms.npz"
    )
    _route_outputs(
        [final_npz],
        env["local_dir"],
        env["global_dir"],
        "merged_histogram_data",
    )
