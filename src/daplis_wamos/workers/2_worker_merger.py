#!/usr/bin/env python3
"""Step 2: sum the step-1 worker histograms into one merged file.

Reads histogram_data/<pixel selection>/histograms_<id>.npy of the newest
step-1 run (see "STEP-1 WORKER FILES"): every worker of that run must be
present and whole, every file must load, and every pair must share one set
of bin edges, or the merge stops with an error. Writes, in
merged_histogram_data/:

    histograms_merged_0.npy         {"q_w": {"counts", "bins"}}, int64 counts
    histograms_merged_0.counts.npy  the same counts as a 2-D array (rows =
                                    pairs), memory-mappable for step 3
    histograms_merged_0.index.npz   bins, pair_labels, and which counts file
                                    the index belongs to (written last)

Single job: only worker 0 does the work.
"""

import os

import numpy as np


def _write_merged(output_dir, hists, bins, info):
    """Write the merged dict and its 2-D side files, each atomically.

    Order: counts, dict, index. The index records the size and mtime of the
    counts file it describes, so a reader can tell a complete set from one
    a crash left half-written, and falls back to the dict.
    """
    os.makedirs(output_dir, exist_ok=True)
    stem = os.path.join(output_dir, "histograms_merged_0")
    labels = list(hists)
    n_bins = bins.size - 1

    counts_part = stem + ".counts.npy.part"
    counts_2d = np.lib.format.open_memmap(
        counts_part, mode="w+", dtype=np.int64, shape=(len(labels), n_bins)
    )
    for row, pair in enumerate(labels):
        counts_2d[row] = hists[pair]["counts"]
    counts_2d.flush()
    del counts_2d
    os.replace(counts_part, stem + ".counts.npy")

    dict_part = stem + ".npy.part"
    with open(dict_part, "wb") as fh:
        np.save(fh, hists)
    os.replace(dict_part, stem + ".npy")

    st = os.stat(stem + ".counts.npy")
    index_part = stem + ".index.npz.part"
    with open(index_part, "wb") as fh:
        np.savez(
            fh,
            bins=bins,
            pair_labels=np.array(labels, dtype=str),
            counts_size=st.st_size,
            counts_mtime_ns=st.st_mtime_ns,
            **info,
        )
    os.replace(index_part, stem + ".index.npz")
    return stem + ".npy"


def merge_histograms(histogram_dir, local_dir=None, global_dir=None):
    """Sum the newest step-1 run's worker files; return the merged path."""
    sel = _select_worker_files(histogram_dir)
    for name, reason in sel["ignored"]:
        print(f"  Left out {name}: {reason}")
    run = sel["run"]
    if run is None:
        raise FileNotFoundError(
            f"No step-1 output with a .meta.json in {histogram_dir}. "
            "Run step 1 (files from an older step 1 cannot be merged)."
        )
    if sel["missing"] or sel["damaged"]:
        raise RuntimeError(
            f"Step-1 run {run['signature']} ({run['num_workers']} workers) is "
            f"incomplete: no output from workers {sel['missing']}, damaged "
            f"files from workers {sel['damaged']}. Rerun those workers "
            "(skip_existing: true, same NUM_WORKERS), then merge again."
        )

    files = sel["files"]
    print(
        f"Merging step-1 run {run['signature']}: {len(files)} worker files, "
        f"{run['n_data_files']} .dat files"
    )

    all_hists = {}
    bins = None
    for file_idx, (_, hist_file) in enumerate(files):
        if file_idx % 10 == 0:
            print(f"  Processing file {file_idx + 1}/{len(files)}")
        # A file that does not load stops the merge: skipping it would
        # silently leave out a worker's share of the data.
        data = np.load(hist_file, allow_pickle=True).item()

        last_bins = None
        for pair, pair_data in data.items():
            pair_bins = pair_data["bins"]
            if pair_bins is not last_bins:
                pair_bins = np.asarray(pair_bins, dtype=np.float64)
                if bins is None:
                    bins = pair_bins
                elif not np.array_equal(pair_bins, bins):
                    raise ValueError(
                        f"Bin edges of {pair} in {hist_file} differ from "
                        "those of the first worker file; the workers were "
                        "not built with the same range."
                    )
                last_bins = pair_data["bins"]

            counts = np.asarray(pair_data["counts"])
            if pair not in all_hists:
                # int64: step-1 files are int32, sums over workers are not
                all_hists[pair] = {"counts": counts.astype(np.int64), "bins": bins}
            else:
                all_hists[pair]["counts"] += counts
        del data

    if not all_hists:
        raise ValueError("Every worker file is empty: nothing to merge.")

    output_dir = os.path.join(histogram_dir, "merged_histogram_data")
    merged_path = _write_merged(
        output_dir,
        all_hists,
        bins,
        {
            "signature": run["signature"],
            "num_workers": run["num_workers"],
            "n_data_files": run["n_data_files"],
        },
    )
    print(f"Saved merged histograms to {merged_path}")
    print(f"Saved row-addressable copy {merged_path[:-4]}.counts.npy")

    _route_outputs([merged_path], local_dir, global_dir, "merged_histogram_data")

    total_counts = sum(int(np.sum(h["counts"])) for h in all_hists.values())
    print("Statistics:")
    print(f"  Non-empty pairs: {len(all_hists)}")
    print(f"  Total coincidences: {total_counts:,}")
    print("Complete!")
    return merged_path


CONFIG_SECTION = "step2_merger"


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
    # Reduce step: sums every worker's histograms_*.npy in one pass, so it
    # always runs as a single job regardless of NUM_WORKERS.
    env = _platform_env()
    # Single job: with a fan-out, every extra worker would redo the
    # whole merge and race to write the same output file.
    if env["worker_id"] != 0:
        print(f"Worker {env['worker_id']}: merge is a single job. Exiting.")
        _sys.exit(0)
    config = _load_config(env["script_dir"])

    histogram_path = _histogram_dir(config)

    print("=" * 70)
    print("DAPLIS: DIRECT-TO-HISTOGRAM MERGER")
    print("=" * 70)
    print(f"Target Histogram Path: {histogram_path}")
    print("=" * 70)

    if not _os.path.isdir(histogram_path):
        print(f"CRITICAL ERROR: histogram path not found: {histogram_path}")
        print("Ensure step 1 (1_worker_histogram_builder.py) has completed.")
        _sys.exit(1)

    try:
        merge_histograms(histogram_path, env["local_dir"], env["global_dir"])
    except Exception as exc:
        print(f"CRITICAL ERROR: {exc}")
        _sys.exit(1)
