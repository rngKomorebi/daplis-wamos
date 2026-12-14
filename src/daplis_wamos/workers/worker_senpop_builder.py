#!/usr/bin/env python3
"""Sensor population, builder: hits per pixel for a share of the .dat files.

Parallel over .dat files: worker <id> of NUM_WORKERS counts the valid
timestamps of every pixel in its files and saves

    <data>/senpop_data/<id>_senpop_numbers.npy

a dict with
    timestamps     valid timestamps per pixel, shape (256,); masked pixels 0
    n_cycles       acquisition cycles read
    max_timestamp  largest valid TDC code seen; the acquisition window is
                   int(max_timestamp * 2500 / 140) ps, as in daplis
    average_rate   this chunk's rate per pixel, counts / (cycles x window),
                   in events/s; the combiner recomputes it from the sums
    n_files, empty_files (no valid timestamp), short_files (no whole cycle);
                   neither kind adds cycles
    worker_id, num_workers, signature, created

The counting and the rate are done here rather than by daplis: every
released daplis takes the number of cycles from a chunk's last file, and
1.4.0 also the window, so one empty or short last file made the rates of
the whole run wrong (negative on the cluster).
"""

import glob
import os

import time
from pathlib import Path

import numpy as np

# Words per TDC row and rows per cycle: 64 TDCs plus one row of cycle data.
TDC_ROWS = 65
# Two 32-bit words of absolute timestamp before every cycle, when the
# acquisition was run with absolute timestamps on.
ABS_HEADER_WORDS = 2


def read_cycles(file: str, timestamps: int, absolute_timestamps=None) -> np.ndarray:
    """Raw words of a .dat file as a (cycles, 65, timestamps) uint32 array.

    ``absolute_timestamps``: True or False as the acquisition was run; None
    tells it from the file size (a file of whole 65*T+2-word cycles that is
    not also whole 65*T-word cycles has the header). A trailing part cycle
    is dropped with a warning instead of crashing the worker, as daplis
    does since 1.4.5.
    """
    raw = np.fromfile(file, dtype=np.uint32)
    plain = TDC_ROWS * timestamps
    if absolute_timestamps is None:
        absolute_timestamps = (
            raw.size % plain != 0 and raw.size % (plain + ABS_HEADER_WORDS) == 0
        )
    header = ABS_HEADER_WORDS if absolute_timestamps else 0
    cycle_words = plain + header
    cycles = raw.size // cycle_words
    if cycles * cycle_words != raw.size:
        print(
            f"Warning: {file} ends in part of a cycle "
            f"({raw.size - cycles * cycle_words} of {cycle_words} words); "
            f"reading its {cycles} whole cycles"
        )
    raw = raw[: cycles * cycle_words].reshape(cycles, cycle_words)
    return raw[:, header:].reshape(cycles, TDC_ROWS, timestamps)


def _load_mask(daughterboard_number: str, motherboard_number: str, params_dir: Path):
    """Masked pixels from <params_dir>/masks/mask_<db>_<mb>.txt.

    The exact name, not a glob: '*B7d_#2*' would also match the mask of
    board #28. The same file step 1 uses.
    """
    mask_file = (
        Path(params_dir)
        / "masks"
        / f"mask_{daughterboard_number}_{motherboard_number}.txt"
    )
    if not mask_file.is_file():
        print(f"Warning: no mask file {mask_file}; no pixels are masked")
        return np.array([], dtype=int)
    return np.atleast_1d(np.genfromtxt(mask_file)).astype(int)


def pixel_coordinates(firmware_version: str) -> np.ndarray:
    """[tdc, position in tdc] -> pixel number, as in daplis."""
    if firmware_version == "2212s":
        return np.arange(256).reshape(4, 64).T
    if firmware_version == "2212b":
        return np.arange(256).reshape(64, 4)
    raise ValueError(f"Firmware version not recognized: {firmware_version}")


def count_file(raw: np.ndarray, pix_coor: np.ndarray):
    """Valid timestamps per pixel (256,) and the largest valid code (-1 if
    the file has none), one TDC row at a time."""
    counts = np.zeros(256, dtype=np.int64)
    max_code = -1
    for tdc in range(64):
        row = raw[:, tdc, :].ravel()
        valid = row[row >= 0x80000000]
        if valid.size == 0:
            continue
        per_position = np.bincount((valid >> 28) & 0x3, minlength=4)
        counts[pix_coor[tdc]] += per_position
        max_code = max(max_code, int((valid & 0xFFFFFFF).max()))
    return counts, max_code


def window_seconds(max_code: int) -> float:
    """Acquisition window from the largest TDC code, as daplis does it."""
    return int(max_code * 2500 / 140) * 1e-12 if max_code > 0 else 0.0


def build_senpop(
    data_path: str,
    worker_id: int,
    num_of_chunks: int,
    daughterboard_number: str,
    motherboard_number: str,
    firmware_version: str,
    timestamps: int,
    params_dir: str,
    apply_mask: bool = True,
    absolute_timestamps: bool = None,
):
    """Count this worker's files; return the path of the .npy written."""
    import hashlib
    import json

    data_path = os.path.abspath(data_path)

    all_files = sorted(glob.glob(os.path.join(data_path, "*.dat")))
    if not all_files:
        raise FileNotFoundError(f"No .dat files found in {data_path}")

    files_to_process = list(np.array_split(all_files, num_of_chunks)[worker_id])
    settings = {
        "data_files": [os.path.basename(f) for f in all_files],
        "num_workers": int(num_of_chunks),
        "timestamps": int(timestamps),
        "boards": [daughterboard_number, motherboard_number, firmware_version],
        "apply_mask": bool(apply_mask),
        "absolute_timestamps": absolute_timestamps,
    }
    signature = hashlib.sha1(json.dumps(settings, sort_keys=True).encode()).hexdigest()[
        :16
    ]

    pix_coor = pixel_coordinates(firmware_version)
    counts = np.zeros(256, dtype=np.int64)
    n_cycles = 0
    max_code = -1
    empty_files, short_files = [], []
    for i, file in enumerate(files_to_process):
        raw = read_cycles(file, timestamps, absolute_timestamps)
        if raw.shape[0] == 0:
            short_files.append(os.path.basename(file))
            continue
        file_counts, file_max = count_file(raw, pix_coor)
        if file_max < 0:
            # Not one valid timestamp in 256 pixels: a broken file, not an
            # acquisition. Its cycles would only dilute the rates.
            empty_files.append(os.path.basename(file))
            continue
        counts += file_counts
        n_cycles += raw.shape[0]
        max_code = max(max_code, file_max)
        if i % 100 == 0:
            print(f"  [{i + 1}/{len(files_to_process)}] {os.path.basename(file)}")

    if apply_mask:
        mask = _load_mask(daughterboard_number, motherboard_number, Path(params_dir))
        counts[mask] = 0

    if empty_files:
        print(
            f"Warning: {len(empty_files)} file(s) hold no valid timestamp: "
            f"{empty_files[:5]}"
        )
    if short_files:
        print(
            f"Warning: {len(short_files)} file(s) hold no whole cycle: "
            f"{short_files[:5]}"
        )

    window = window_seconds(max_code)
    with np.errstate(divide="ignore", invalid="ignore"):
        rate = counts / (n_cycles * window) if n_cycles and window > 0 else None
    if rate is None:
        rate = np.full(256, np.nan)
        print("Warning: no valid timestamps in this chunk; its rates are NaN")

    output_dir = Path(data_path) / "senpop_data"
    output_dir.mkdir(parents=True, exist_ok=True)
    out = output_dir / f"{worker_id}_senpop_numbers.npy"
    with open(str(out) + ".part", "wb") as fh:
        np.save(
            fh,
            {
                "timestamps": counts,
                "n_cycles": int(n_cycles),
                "max_timestamp": int(max_code),
                "average_rate": rate,
                "n_files": len(files_to_process),
                "empty_files": empty_files,
                "short_files": short_files,
                "worker_id": int(worker_id),
                "num_workers": int(num_of_chunks),
                "signature": signature,
                "created": time.time(),
            },
        )
    os.replace(str(out) + ".part", out)
    print(
        f"Worker {worker_id}: {len(files_to_process)} files, {n_cycles} cycles, "
        f"window {window * 1e6:.3f} us -> {out}"
    )
    return out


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


def _optional_bool(v):
    """None/'auto' -> None, otherwise _to_bool."""
    if v is None or str(v).strip().lower() in ("", "auto", "none"):
        return None
    return _to_bool(v)


if __name__ == "__main__":
    env = _platform_env()
    config = _load_config(env["script_dir"])

    try:
        data_path = _data_path(config)
        params_dir = _cfg(config, "params_dir")
        if not params_dir:
            raise KeyError("config.json must set 'params_dir' (the pixel mask)")
    except (KeyError, ValueError) as exc:
        print(f"CRITICAL ERROR: {exc}")
        _sys.exit(1)

    print("=" * 70)
    print(
        f"DAPLIS: SENSOR POPULATION BUILDER {env['worker_id']}/"
        f"{env['num_of_chunks'] - 1}"
    )
    print("=" * 70)
    print(f"Data:   {data_path}")
    print(f"Output: {data_path}/senpop_data/")
    print("=" * 70)

    out_npy = build_senpop(
        data_path=data_path,
        worker_id=env["worker_id"],
        num_of_chunks=env["num_of_chunks"],
        daughterboard_number=_cfg(config, "daughterboard_number"),
        motherboard_number=_cfg(config, "motherboard_number"),
        firmware_version=_cfg(config, "firmware_version"),
        timestamps=int(_cfg(config, "timestamps")),
        params_dir=params_dir,
        absolute_timestamps=_optional_bool(_cfg(config, "absolute_timestamps")),
    )
    _route_outputs([out_npy], env["local_dir"], env["global_dir"], "senpop_data")
