#!/usr/bin/env python3
"""Final merge: the step-1 worker histograms -> one final_histograms.npz.

The alternative to step 2: the same worker files and the same checks (the
newest step-1 run only, every worker present and whole, every file
loadable, one set of bin edges), written as a compressed 2-D array:

    merged_histogram_data/final_histograms.npz   bins, counts (pairs x bins,
                                                 int64), pair_labels

Step 4 combines these across datasets; step 3 and fit_combined can fit one
directly. ``expected_count`` > 0 waits (up to 2 h) until that many workers
of the newest run have written their files.

Single job: only worker 0 does the work.
"""

import os
import sys
import time

import numpy as np


def _wait_for_run(histogram_path, expected_count, max_wait=7200, poll=30):
    """Poll until the newest step-1 run has expected_count whole files."""
    elapsed = 0
    while True:
        sel = _select_worker_files(histogram_path)
        n_found = len(sel["files"])
        if n_found >= expected_count and not sel["missing"]:
            print(f"All {n_found} worker files present. Proceeding...")
            return
        if elapsed >= max_wait:
            print(
                f"ERROR: Timed out after {max_wait}s waiting for "
                f"{expected_count} worker files (found {n_found})."
            )
            sys.exit(1)
        print(
            f"Waiting for files: {n_found}/{expected_count} present "
            f"({elapsed}s elapsed, timeout {max_wait}s)..."
        )
        time.sleep(poll)
        elapsed += poll


def merge_on_cluster(histogram_path, expected_count=0):
    """Sum the newest step-1 run's worker files into final_histograms.npz.

    Parameters
    ----------
    histogram_path : str
        Pixel-selection directory (e.g. histogram_data/0-255x0-255) holding
        the histograms_<id>.npy and .meta.json files of step 1.
    expected_count : int
        If > 0, poll until this many worker files of the newest run are
        present (handles filesystem sync delay).
    """
    print("=" * 70)
    print("FINAL HISTOGRAM MERGE ON CLUSTER")
    print("=" * 70)

    histogram_path = os.path.abspath(histogram_path)
    if expected_count > 0:
        _wait_for_run(histogram_path, expected_count)

    sel = _select_worker_files(histogram_path)
    for name, reason in sel["ignored"]:
        print(f"  Left out {name}: {reason}")
    run = sel["run"]
    if run is None:
        print(f"ERROR: no step-1 output with a .meta.json in {histogram_path}")
        sys.exit(1)
    if sel["missing"] or sel["damaged"]:
        print(
            f"ERROR: step-1 run {run['signature']} ({run['num_workers']} "
            f"workers) is incomplete: no output from workers {sel['missing']}, "
            f"damaged files from workers {sel['damaged']}. Rerun those workers "
            "(skip_existing: true, same NUM_WORKERS), then merge again."
        )
        sys.exit(1)

    histogram_files = [path for _, path in sel["files"]]
    print(f"Merging step-1 run {run['signature']}: {len(histogram_files)} files\n")

    # Sum the worker files one at a time: only one file plus the running
    # totals are in memory.
    print("Summing histogram files...")
    totals = {}
    bins = None

    for idx, file in enumerate(histogram_files):
        print(f"  Adding {os.path.basename(file)} ({idx + 1}/{len(histogram_files)})")
        # A file that does not load stops the merge (np.load raises).
        data = np.load(file, allow_pickle=True).item()

        last_bins = None
        for pair, hist_data in data.items():
            if hist_data["bins"] is not last_bins:
                pair_bins = np.asarray(hist_data["bins"], dtype=np.float64)
                if bins is None:
                    bins = pair_bins
                    print(
                        f"  Bins: {bins.size - 1} bins from {bins[0]:.0f} "
                        f"to {bins[-1]:.0f} ps"
                    )
                elif not np.array_equal(pair_bins, bins):
                    print(
                        f"ERROR: bin edges of {pair} in {file} differ from the "
                        "first worker file's; the workers were not built with "
                        "the same range."
                    )
                    sys.exit(1)
                last_bins = hist_data["bins"]
            counts = hist_data["counts"]
            if pair in totals:
                totals[pair] += counts
            else:
                # int64: step-1 files are int32, sums over workers are not
                totals[pair] = counts.astype(np.int64)
        del data

    print(f"OK: summed {len(histogram_files)} files into {len(totals)} pixel pairs")

    if bins is None:
        print("ERROR: every histogram file was empty")
        sys.exit(1)
    n_bins = bins.size - 1

    # Drop empty pairs
    pairs_sorted = sorted(pair for pair, c in totals.items() if c.any())
    n_pairs = len(pairs_sorted)
    n_empty = len(totals) - n_pairs
    print(f"OK: kept {n_pairs} non-empty pairs")
    if n_empty > 0:
        print(f"  Removed {n_empty} empty pairs")

    # Create 2D array, releasing each per-pair array as it is copied in
    print("\nCreating 2D array...")
    counts_2d = np.zeros((n_pairs, n_bins), dtype=np.int64)
    for i, pair in enumerate(pairs_sorted):
        counts_2d[i, :] = totals.pop(pair)
    del totals

    # Write to a side file and rename it, so a crash never leaves a
    # half-written final_histograms.npz behind.
    print("\nSaving final merged file...")
    output_subdir = os.path.join(histogram_path, "merged_histogram_data")
    os.makedirs(output_subdir, exist_ok=True)
    output_file = os.path.join(output_subdir, "final_histograms.npz")
    with open(output_file + ".part", "wb") as fh:
        np.savez_compressed(
            fh,
            bins=bins,
            counts=counts_2d,
            pair_labels=np.array(pairs_sorted, dtype=str),
            signature=run["signature"],
        )
    os.replace(output_file + ".part", output_file)

    file_size_mb = os.path.getsize(output_file) / 1024 / 1024
    total_counts = np.sum(counts_2d)

    print("\n" + "=" * 70)
    print("MERGE COMPLETE!")
    print("=" * 70)
    print(f"Output file: {output_file}")
    print(f"File size: {file_size_mb:.2f} MB")
    print(f"Pixel pairs: {n_pairs}")
    print(f"Bins per pair: {n_bins}")
    print(f"Bin width: {bins[1] - bins[0]:.2f} ps")
    print(f"Total coincidences: {total_counts:,}")
    print("=" * 70)
    print("\nTo load it in Python:")
    print("  import numpy as np")
    print("  data = np.load('final_histograms.npz')")
    print("  bins, counts, pairs = data['bins'], data['counts'], data['pair_labels']")
    print("=" * 70)
    return output_file


CONFIG_SECTION = "final_merge"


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


# ============================================================================
# STEP-1 WORKER FILES
# ============================================================================
# Step 1 writes histograms_<id>.npy, then histograms_<id>.meta.json: the run
# signature (a hash of the data files and every setting that changes the
# counts), the worker id and count, and the size of the finished .npy.
# The mergers take the newest run only, and only when every one of its
# workers is present and whole; anything else in the folder is reported
# and left out. The copies in steps 1 and 2 and the final merge must stay
# identical (tests/test_handshake.py checks them).
# ============================================================================

import re as _re

_META_FORMAT = 1


def _run_signature(settings):
    """Short hash of everything that makes two step-1 runs the same run."""
    import hashlib

    text = _json.dumps(settings, sort_keys=True, default=str)
    return hashlib.sha1(text.encode()).hexdigest()[:16]


def _read_meta(path):
    """A worker's meta dict, or None if it is missing or unreadable."""
    try:
        with open(path, encoding="utf-8") as fh:
            meta = _json.load(fh)
    except (OSError, ValueError):
        return None
    if not isinstance(meta, dict) or meta.get("format") != _META_FORMAT:
        return None
    return meta


def _write_json_atomic(path, obj):
    """Write JSON to a side file and rename it, so no reader sees half."""
    tmp = str(path) + ".part"
    with open(tmp, "w", encoding="utf-8") as fh:
        _json.dump(obj, fh, indent=1)
    _os.replace(tmp, str(path))


def _worker_file_ok(histogram_dir, worker_id, meta):
    """True if the worker's .npy exists with the size its meta records."""
    npy = _os.path.join(histogram_dir, f"histograms_{worker_id}.npy")
    try:
        return _os.path.getsize(npy) == meta.get("npy_bytes")
    except OSError:
        return False


def _select_worker_files(histogram_dir):
    """Pick the step-1 run to merge and say what is wrong with it.

    The run of the newest meta file is the one to merge. Returns a dict:
    ``run`` (its meta, None if there is no meta file at all), ``files``
    ([(id, path)] of its whole worker files), ``missing`` and ``damaged``
    (worker ids of that run without a file, or with a file of the wrong
    size), and ``ignored`` ([(file name, reason)] for everything else).
    """
    names = sorted(_os.listdir(histogram_dir))
    metas, ignored = {}, []
    for name in names:
        m = _re.match(r"^histograms_(\d+)\.meta\.json$", name)
        if not m:
            continue
        meta = _read_meta(_os.path.join(histogram_dir, name))
        if meta is None or meta.get("worker_id") != int(m.group(1)):
            ignored.append((name, "unreadable meta file"))
            continue
        metas[int(m.group(1))] = meta
    for name in names:
        m = _re.match(r"^histograms_(\d+)\.npy$", name)
        if m and int(m.group(1)) not in metas:
            ignored.append((name, "no .meta.json (older step 1, or being written)"))

    result = {"run": None, "files": [], "missing": [], "damaged": []}
    result["ignored"] = ignored
    if not metas:
        return result
    run = max(metas.values(), key=lambda meta: meta.get("created", 0))
    sig, n = run["signature"], int(run["num_workers"])
    result["run"] = run
    for k, meta in sorted(metas.items()):
        if meta["signature"] != sig or k >= n:
            reason = f"from another step-1 run ({meta['signature']})"
            ignored.append((f"histograms_{k}.npy", reason))
    for k in range(n):
        meta = metas.get(k)
        if meta is None or meta["signature"] != sig:
            result["missing"].append(k)
        elif not _worker_file_ok(histogram_dir, k, meta):
            result["damaged"].append(k)
        else:
            path = _os.path.join(histogram_dir, f"histograms_{k}.npy")
            result["files"].append((k, path))
    return result


# END OF STEP-1 WORKER FILES


if __name__ == "__main__":
    env = _platform_env()
    # Single job: with a fan-out, every extra worker would redo the
    # whole merge and race to write the same output file.
    if env["worker_id"] != 0:
        print(f"Worker {env['worker_id']}: final merge is a single job. Exiting.")
        _sys.exit(0)
    config = _load_config(env["script_dir"])

    histogram_path = _histogram_dir(config)
    expected_count = int(_cfg(config, "expected_count", 0))

    print("=" * 70)
    print("DAPLIS: FINAL MERGE - histograms_*.npy -> final_histograms.npz")
    print("=" * 70)
    print(f"Histogram path: {histogram_path}")
    print(f"Expected files: {expected_count or 'no polling'}")
    print("=" * 70)

    if not _os.path.isdir(histogram_path):
        print(f"ERROR: Path does not exist: {histogram_path}")
        _sys.exit(1)

    final_npz = merge_on_cluster(histogram_path, expected_count=expected_count)

    _route_outputs(
        [final_npz],
        env["local_dir"],
        env["global_dir"],
        "merged_histogram_data",
    )
