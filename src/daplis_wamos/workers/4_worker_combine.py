#!/usr/bin/env python3
"""
Dataset Combiner
================
Loads final_histograms.npz from multiple dataset folders, validates that bin
edges are identical across all of them, then sums counts over the union of
pixel pairs and writes a single combined final_histograms.npz.

Pairs absent from a given dataset contribute zero counts for that dataset
(union strategy).

The output, <base_dir>/combined/<combined_name>/histogram_data/<pixels>/
merged_histogram_data/final_histograms.npz, can be fitted like any other
dataset: set data_folder to "combined/<combined_name>" for step 3 or
fit_combined.

Single job: only worker 0 does the work.
"""

import os
import sys
import zipfile
from pathlib import Path

import numpy as np


def _member_shape(npz_path, key):
    """Shape of one array in an .npz, read from its header alone.

    np.load on an .npz decompresses an array whenever it is touched; the
    header gives the shape without that.
    """
    with zipfile.ZipFile(str(npz_path)) as zf:
        with zf.open(f"{key}.npy") as fh:
            version = np.lib.format.read_magic(fh)
            if version == (1, 0):
                shape, _, _ = np.lib.format.read_array_header_1_0(fh)
            else:
                shape, _, _ = np.lib.format.read_array_header_2_0(fh)
    return shape


def validate_npz(path: Path):
    if not path.exists():
        return f"NOT FOUND: {path}"
    try:
        with zipfile.ZipFile(str(path)) as zf:
            names = set(zf.namelist())
        for key in ("bins", "counts", "pair_labels"):
            if f"{key}.npy" not in names:
                return f"MISSING KEY '{key}': {path}"
        counts_shape = _member_shape(path, "counts")
        if len(counts_shape) != 2:
            return f"counts is not 2D: {path}"
        if counts_shape[0] != _member_shape(path, "pair_labels")[0]:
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
        elif ref_bins.shape != bins.shape or not np.allclose(ref_bins, bins, atol=1e-6):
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
        print(f"  {path}\n" f"    {len(labels)} pairs, total counts: {counts.sum():,}")
        del counts

    # Side file and rename: a crash never leaves a half-written output
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    part = str(out_npz) + ".part"
    with open(part, "wb") as fh:
        np.savez_compressed(
            fh,
            bins=ref_bins,
            counts=combined_counts,
            pair_labels=np.array(all_labels, dtype=str),
        )
    os.replace(part, str(out_npz))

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
    return out_npz


CONFIG_SECTION = "step4_combine_datasets"


# ============================================================================
# WAMOS PLATFORM HANDSHAKE
# ============================================================================
# Every wamos script is self-contained: it carries its own copy of these
# helpers so the master app can ship a single .py plus config.json to a node.
# The copies must stay identical (tests/test_handshake.py checks them).
#
#   WORKER_ID          — index of this worker (0-based)
#   NUM_WORKERS        — total number of workers in this step
#   LOCAL_OUTPUT_PATH  — per-job folder the platform watches for telemetry
#   GLOBAL_OUTPUT_PATH — batch folder that receives an export copy of each
#                        step's outputs; no step reads its input from there
#
# Everything else comes from config.json in the current working directory.
# The data lives under base_dir (an absolute path), never next to the script.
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
    with open(cfg_path, encoding="utf-8") as fh:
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
    """Pixel list from config: '0-255', '22,23,24', '0-3,7', '5', 5, a list.

    None and '' give an empty list.
    """
    if s is None:
        return []
    if isinstance(s, (list, tuple)):
        return [int(x) for x in s]
    out = []
    for part in str(s).split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start, end = part.split("-")
            out.extend(range(int(start), int(end) + 1))
        else:
            out.append(int(part))
    return out


def _to_bool(v):
    if isinstance(v, bool):
        return v
    return str(v).strip().lower() in ("true", "1", "yes", "on")


def _range_text(values):
    """[0, 1, 2, 5, 7, 8] -> '0-2,5,7-8' (sorted, repeats dropped)."""
    runs = []
    for v in sorted({int(v) for v in values}):
        if runs and v == runs[-1][1] + 1:
            runs[-1][1] = v
        else:
            runs.append([v, v])
    return ",".join(f"{a}-{b}" if b > a else f"{a}" for a, b in runs)


def _pixels_tag(left, right):
    """Folder name of a pixel selection: '<left>x<right>' as _range_text.

    A contiguous range keeps the name it always had ('0-26x0-255'); any
    other selection gets a name of its own ('0,26x0-255'), so two selections
    never share a folder. A name over 80 characters becomes the outer pixels
    plus a hash of the full name.
    """
    name = f"{_range_text(left)}x{_range_text(right)}"
    if len(name) > 80:
        import hashlib

        digest = hashlib.sha1(name.encode()).hexdigest()[:10]
        name = f"{min(left)}-{max(left)}x{min(right)}-{max(right)}_{digest}"
    return name


def _pixel_dirname(config):
    """The '<left>x<right>' folder step 1 writes for the configured pixels.

    A dithered run ('dither': true in 'common') writes to
    '<left>x<right>_dither', so it never mixes with a plain one.
    """
    name = _pixels_tag(
        _parse_range(_cfg(config, "pixels_left")),
        _parse_range(_cfg(config, "pixels_right")),
    )
    return name + ("_dither" if _to_bool(_cfg(config, "dither", False)) else "")


def _data_root(config):
    """base_dir: the absolute folder every data folder hangs off.

    Required: data paths never resolve against the execution directory, and
    a script must not fall back to somebody's home folder.
    """
    root = _cfg(config, "base_dir")
    if not root:
        raise KeyError("config.json must set 'base_dir' (an absolute path)")
    if not _os.path.isabs(str(root)):
        raise ValueError(f"'base_dir' must be an absolute path, got '{root}'")
    return str(root)


def _data_path(config):
    """<base_dir>/<data_folder>; an absolute data_folder is used as it is."""
    data_folder = _cfg(config, "data_folder") or _cfg(config, "data_path")
    if not data_folder:
        raise KeyError("config.json must contain 'data_folder' or 'data_path'")
    if _os.path.isabs(str(data_folder)):
        return str(data_folder)
    return _os.path.join(_data_root(config), str(data_folder))


def _histogram_dir(config):
    """<base_dir>/<data_folder>/histogram_data/<pixel selection>."""
    return _os.path.join(_data_path(config), "histogram_data", _pixel_dirname(config))


def _route_outputs(sources, local_dir=None, global_dir=None, global_subdir=""):
    """Copy finished artefacts to the platform's local and global folders.

    The canonical copy always stays in the data folder; these are the extra
    copies for the DAPLIS UI (local) and the batch export (global).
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
    """Read the four platform environment variables.

    Also makes stdout/stderr replace characters the job's encoding cannot
    show, so a non-UTF-8 log never crashes a run part-way through.
    """
    for stream in (_sys.stdout, _sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass
    return {
        "worker_id": int(_os.environ.get("WORKER_ID", 0)),
        "num_of_chunks": int(_os.environ.get("NUM_WORKERS", 1)),
        "local_dir": _os.environ.get("LOCAL_OUTPUT_PATH", None),
        "global_dir": _os.environ.get("GLOBAL_OUTPUT_PATH", None),
        "script_dir": _os.getcwd(),
    }


# END OF WAMOS PLATFORM HANDSHAKE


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
    repeated = sorted({f for f in data_folders if list(data_folders).count(f) > 1})
    if repeated:
        print(f"CRITICAL ERROR: data_folders lists {repeated} more than once")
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
