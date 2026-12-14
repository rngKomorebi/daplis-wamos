#!/usr/bin/env python3
"""Sensor population, combiner: one rate per pixel from every builder file.

Loads the <id>_senpop_numbers.npy files of the newest builder run from
<data>/senpop_data/; every worker of that run must be present. Rates come
from the sums over the whole run,

    rate = sum(counts) / (sum(cycles) x window),

with the window from the largest TDC code any worker saw, so short files,
empty files and uneven chunks all weigh what they hold. Saves:

    <data>/senpop_data/senpop_combined.png       sensor population plot
    <data>/senpop_data/senpop_combined_fig.pkl   pickled Figure
    <data>/senpop_data/senpop_combined_data.pkl  dict: "average_rate" (256,),
        "timestamps" (256, summed), "n_files", "n_cycles", "window_s",
        "empty_files", "short_files", "signature"

Single job: only worker 0 does the work.
"""

import pickle
import re
import sys
import time
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

matplotlib.use("Agg")

_FILE_RE = re.compile(r"^(\d+)_senpop_numbers\.npy$")


def window_seconds(max_code: int) -> float:
    """Acquisition window from the largest TDC code, as daplis does it."""
    return int(max_code * 2500 / 140) * 1e-12 if max_code > 0 else 0.0


def select_run(senpop_dir: Path):
    """The newest builder run in senpop_dir.

    Returns (files of that run by worker id, number of its workers, worker
    ids with no file, notes on every other file). A file that does not
    load raises: leaving it out would drop a worker's share silently.
    """
    runs, notes = {}, []
    for path in sorted(senpop_dir.glob("*_senpop_numbers.npy")):
        m = _FILE_RE.match(path.name)
        if not m:
            notes.append(f"{path.name}: not a builder file name")
            continue
        data = np.load(path, allow_pickle=True).item()
        if "n_cycles" not in data:
            notes.append(f"{path.name}: written by an older builder (no cycle count)")
            continue
        runs.setdefault(data["signature"], {})[int(m.group(1))] = data
    if not runs:
        return {}, 0, [], notes
    newest = max(runs, key=lambda s: max(d["created"] for d in runs[s].values()))
    for sig, files in runs.items():
        if sig != newest:
            notes.append(f"{len(files)} file(s) from another builder run ({sig})")
    files = runs[newest]
    n = int(next(iter(files.values()))["num_workers"])
    extra = sorted(k for k in files if k >= n)
    if extra:
        notes.append(f"worker ids {extra} are past the run's {n} workers")
    files = {k: d for k, d in files.items() if k < n}
    missing = [k for k in range(n) if k not in files]
    return files, n, missing, notes


def combine(files):
    """Sum the workers of one run into counts, cycles and rates."""
    counts = np.zeros(256, dtype=np.int64)
    n_cycles = n_files = 0
    max_code = -1
    empty, short = [], []
    for k in sorted(files):
        d = files[k]
        counts += np.asarray(d["timestamps"], dtype=np.int64)
        n_cycles += int(d["n_cycles"])
        n_files += int(d["n_files"])
        max_code = max(max_code, int(d["max_timestamp"]))
        empty += list(d["empty_files"])
        short += list(d["short_files"])
    window = window_seconds(max_code)
    if n_cycles == 0 or window <= 0:
        raise ValueError(
            "No valid timestamp in any file of the run: the rates are undefined."
        )
    rate = counts / (n_cycles * window)
    if not np.all(np.isfinite(rate)) or np.any(rate < 0):
        raise ValueError("Negative or non-finite rates: the input files are broken.")
    return {
        "average_rate": rate,
        "timestamps": counts,
        "n_files": n_files,
        "n_cycles": n_cycles,
        "window_s": window,
        "empty_files": empty,
        "short_files": short,
    }


def combine_and_plot(
    data_path: str,
    y_scale: str = "linear",
    expected_count: int = 0,
):
    """Combine the newest builder run, plot it, pickle it; return the paths."""
    data_path = Path(data_path).resolve()
    senpop_dir = data_path / "senpop_data"

    # --- Poll until the run's files appear (Lustre/GPFS lag guard) ---
    max_wait, poll_interval, elapsed = 7200, 30, 0
    while True:
        files, n_workers, missing, notes = select_run(senpop_dir)
        found = len(files)
        if expected_count <= 0 or (found >= expected_count and not missing):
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

    for note in notes:
        print(f"  Left out {note}")
    if not files:
        print(f"ERROR: no builder files of the current format in {senpop_dir}")
        print("       Run worker_senpop_builder.py first.")
        sys.exit(1)
    if missing:
        print(
            f"ERROR: the builder run has {n_workers} workers, but workers "
            f"{missing} wrote no file. Rerun them, then combine again."
        )
        sys.exit(1)

    try:
        combined_data = combine(files)
    except ValueError as exc:
        print(f"ERROR: {exc}")
        sys.exit(1)
    combined_data["signature"] = next(iter(files.values()))["signature"]
    combined_rate = combined_data["average_rate"]
    n_files = combined_data["n_files"]
    n_pixels = len(combined_rate)

    print(
        f"Combined {len(files)} workers | {n_files} .dat files | "
        f"{combined_data['n_cycles']} cycles | window "
        f"{combined_data['window_s'] * 1e6:.3f} us | {n_pixels} pixels"
    )
    if combined_data["empty_files"]:
        print(
            f"Note: {len(combined_data['empty_files'])} file(s) with no valid "
            f"timestamp: {combined_data['empty_files'][:5]}"
        )
    if combined_data["short_files"]:
        print(
            f"Note: {len(combined_data['short_files'])} file(s) with no whole "
            f"cycle: {combined_data['short_files'][:5]}"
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
    print("  with open('senpop_combined_data.pkl', 'rb') as f:")
    print("      d = pickle.load(f)")
    print("  # d['average_rate'], d['timestamps'], d['n_files'], d['window_s']")
    print("=" * 60)
    return [out_png, out_fig_pkl, out_data_pkl]


CONFIG_SECTION = "senpop"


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
        print(f"Worker {env['worker_id']}: senpop combine is a single job. Exiting.")
        _sys.exit(0)
    config = _load_config(env["script_dir"])

    try:
        data_path = _data_path(config)
    except (KeyError, ValueError) as exc:
        print(f"CRITICAL ERROR: {exc}")
        _sys.exit(1)

    print("=" * 70)
    print("DAPLIS: SENSOR POPULATION COMBINER")
    print("=" * 70)
    print(f"Data:    {data_path}")
    print("=" * 70)

    written = combine_and_plot(
        data_path=data_path,
        y_scale=_cfg(config, "y_scale", "linear"),
        expected_count=int(_cfg(config, "expected_count", 0)),
    )

    _route_outputs(written, env["local_dir"], env["global_dir"], "senpop_data")
