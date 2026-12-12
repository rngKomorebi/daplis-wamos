#!/usr/bin/env python3
"""Worker: sensor population data for a chunk of .dat files.

Divides all .dat files among workers by index, collects timestamps
and average count rates from this worker's slice, then saves:

    <data_path>/senpop_data/<worker_id>_senpop_numbers.npy

The .npy file contains a dict:
    timestamps    — raw timestamp arrays per pixel
    average_rate  — average count rate per pixel
"""

import argparse
import glob
import os
from pathlib import Path

import numpy as np
from daplis.functions import sensor_plot


def build_senpop(
    data_path: str,
    worker_id: int,
    num_of_chunks: int,
    daughterboard_number: str,
    motherboard_number: str,
    firmware_version: str,
    timestamps: int,
) -> None:
    data_path = os.path.abspath(data_path)

    all_files = sorted(glob.glob(os.path.join(data_path, "*.dat")))
    if not all_files:
        raise FileNotFoundError(f"No .dat files found in {data_path}")

    file_chunks = np.array_split(all_files, num_of_chunks)
    files_to_process = file_chunks[worker_id]

    if len(files_to_process) == 0:
        print(f"Worker {worker_id}: no files assigned, exiting.")
        return

    timestamps_data, rates = sensor_plot.collect_data_and_apply_mask(
        files_to_process,
        daughterboard_number,
        motherboard_number,
        firmware_version,
        timestamps,
        calculate_rates=True,
    )

    output_dir = Path(data_path) / "senpop_data"
    output_dir.mkdir(parents=True, exist_ok=True)

    np.save(
        output_dir / f"{worker_id}_senpop_numbers.npy",
        {"timestamps": timestamps_data, "average_rate": rates},
    )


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
    env = _platform_env()
    config = _load_config(env["script_dir"])

    data_folder = _cfg(config, "data_folder") or _cfg(config, "data_path")
    if not data_folder:
        print("CRITICAL ERROR: config.json must contain 'data_folder'")
        _sys.exit(1)
    data_path = _os.path.join(_data_root(config), data_folder)

    print("=" * 70)
    print(f"DAPLIS: SENSOR POPULATION BUILDER {env['worker_id']}/"
          f"{env['num_of_chunks'] - 1}")
    print("=" * 70)
    print(f"Data:   {data_path}")
    print(f"Output: {data_path}/senpop_data/")
    print("=" * 70)

    build_senpop(
        data_path=data_path,
        worker_id=env["worker_id"],
        num_of_chunks=env["num_of_chunks"],
        daughterboard_number=_cfg(config, "daughterboard_number"),
        motherboard_number=_cfg(config, "motherboard_number"),
        firmware_version=_cfg(config, "firmware_version"),
        timestamps=int(_cfg(config, "timestamps")),
    )

    out_npy = _os.path.join(
        data_path, "senpop_data", f"{env['worker_id']}_senpop_numbers.npy"
    )
    _route_outputs(
        [out_npy], env["local_dir"], env["global_dir"], "senpop_data"
    )
