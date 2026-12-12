#!/usr/bin/env python3
"""
Dataset Combiner
================
Loads final_histograms.npz from multiple dataset folders, validates that bin
edges are identical across all of them, then sums counts over the union of
pixel pairs and writes a single combined final_histograms.npz.

Pairs absent from a given dataset contribute zero counts for that dataset
(union strategy).
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np


def validate_npz(path: Path):
    if not path.exists():
        return f"NOT FOUND: {path}"
    try:
        data = np.load(str(path), mmap_mode="r")
        for key in ("bins", "counts", "pair_labels"):
            if key not in data:
                return f"MISSING KEY '{key}': {path}"
        if data["counts"].ndim != 2:
            return f"counts is not 2D: {path}"
        if data["counts"].shape[0] != len(data["pair_labels"]):
            return f"counts/pair_labels shape mismatch: {path}"
    except Exception as exc:
        return f"LOAD ERROR ({exc}): {path}"
    return None


def combine(npz_paths: list, out_npz: Path):
    print("=" * 70)
    print(f"DATASET COMBINER — {len(npz_paths)} datasets")
    print("=" * 70)

    # Pass 1: labels and bins only (an .npz loads each key on access, so the
    # counts are not decompressed here). Pass 2 adds one dataset's counts at
    # a time — the old version held every dataset in memory at once.
    labels_per_dataset = []
    ref_bins = None

    for path in npz_paths:
        err = validate_npz(Path(path))
        if err:
            print(f"ERROR: {err}")
            sys.exit(1)

        data = np.load(str(path))
        bins = np.array(data["bins"])
        pair_labels = list(data["pair_labels"].astype(str))

        if ref_bins is None:
            ref_bins = bins
            print(
                f"  Bins: {len(bins)-1} bins, "
                f"{bins[0]:.0f} to {bins[-1]:.0f} ps, "
                f"width {bins[1]-bins[0]:.2f} ps"
            )
        elif not np.allclose(ref_bins, bins, atol=1e-6):
            print(
                f"ERROR: bin edges in {path} differ from first dataset — cannot combine"
            )
            sys.exit(1)

        labels_per_dataset.append(pair_labels)

    # Union of all pair labels across all datasets
    all_labels = sorted({lbl for labels in labels_per_dataset for lbl in labels})
    n_pairs = len(all_labels)
    n_bins = ref_bins.size - 1
    label_to_idx = {lbl: i for i, lbl in enumerate(all_labels)}

    print(f"\n  Union: {n_pairs} unique pairs across all datasets")
    print("  Summing counts...")

    combined_counts = np.zeros((n_pairs, n_bins), dtype=np.int64)
    for path, labels in zip(npz_paths, labels_per_dataset):
        counts = np.load(str(path))["counts"]
        rows = np.array([label_to_idx[lbl] for lbl in labels], dtype=np.intp)
        combined_counts[rows] += counts
        print(
            f"  {path}\n"
            f"    {len(labels)} pairs, total counts: {counts.sum():,}"
        )
        del counts

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        str(out_npz),
        bins=ref_bins,
        counts=combined_counts,
        pair_labels=np.array(all_labels, dtype=str),
    )

    file_size_mb = os.path.getsize(str(out_npz)) / 1024 / 1024
    total_counts = combined_counts.sum()

    print("\n" + "=" * 70)
    print("COMBINE COMPLETE!")
    print("=" * 70)
    print(f"Output:            {out_npz}")
    print(f"File size:         {file_size_mb:.2f} MB")
    print(f"Pixel pairs:       {n_pairs}")
    print(f"Bins per pair:     {n_bins}")
    print(f"Total coincidences:{total_counts:,}")
    print("=" * 70)


CONFIG_SECTION = "step4_combine_datasets"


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
    # Single job: with a fan-out, every extra worker would redo the
    # whole merge and race to write the same output file.
    if env["worker_id"] != 0:
        print(f"Worker {env['worker_id']}: dataset combine is a single job. Exiting.")
        _sys.exit(0)
    config = _load_config(env["script_dir"])

    # Dataset folders to combine, resolved under base_dir.
    # Falls back to the single `data_folder` so the step is a no-op passthrough
    # when only one dataset is present.
    data_folders = _cfg(config, "data_folders", None)
    if not data_folders:
        single = _cfg(config, "data_folder") or _cfg(config, "data_path")
        data_folders = [single] if single else []
    if not data_folders:
        print("CRITICAL ERROR: no 'data_folders' (or 'data_folder') in config.json")
        _sys.exit(1)

    pix_dir = _pixel_dirname(config)

    combined_name = _cfg(config, "combined_name", "")
    if not combined_name:
        combined_name = "combined_" + "_".join(
            _os.path.basename(str(f).rstrip("/\\")) for f in data_folders
        )

    npz_paths = []
    missing = False
    for folder in data_folders:
        npz = _os.path.join(
            _data_root(config),
            folder,
            "histogram_data",
            pix_dir,
            "merged_histogram_data",
            "final_histograms.npz",
        )
        if not _os.path.isfile(npz):
            print(f"ERROR: final_histograms.npz not found for {folder}")
            print(f"       Expected: {npz}")
            missing = True
        else:
            print(f"  OK: {npz}")
            npz_paths.append(npz)

    if missing:
        print("\nAborting: run the final merge for every dataset first.")
        _sys.exit(1)

    combined_dir = _os.path.join(
        _data_root(config),
        "combined",
        combined_name,
        "histogram_data",
        pix_dir,
        "merged_histogram_data",
    )
    out_npz = _Path(combined_dir) / "final_histograms.npz"

    combine(npz_paths, out_npz)

    _route_outputs(
        [out_npz],
        env["local_dir"],
        env["global_dir"],
        "merged_histogram_data",
    )
