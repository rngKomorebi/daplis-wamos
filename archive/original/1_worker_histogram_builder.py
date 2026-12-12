#!/usr/bin/env python3

import glob
import os
from pathlib import Path
from typing import Dict, List

import numpy as np
from daplis.functions import calibrate as cb
from daplis.functions import unpack as f_up
from daplis.functions import utils
from numba import njit


def _load_mask(
    daughterboard_number: str, motherboard_number: str, params_dir: Path
):
    """Load pixel mask from the params directory passed at runtime."""
    masks_dir = params_dir / "masks"
    mask_files = glob.glob(
        str(masks_dir / f"*{daughterboard_number}_{motherboard_number}*")
    )
    if not mask_files:
        print(
            f"Warning: no mask file found in {masks_dir} for {daughterboard_number}_{motherboard_number}"
        )
        return np.array([], dtype=int)
    return np.genfromtxt(mask_files[0]).astype(int)


# ============================================================================
# OPTIMIZED CALCULATE_DIFFERENCES (from zarr builder)
# ============================================================================


@njit
def _compute_deltas_numba(timestamps_q, timestamps_w, delta_window):
    """Numba-compiled inner loop for maximum performance."""
    deltas_list = []
    window_start = 0
    n_w = len(timestamps_w)

    for t_q in timestamps_q:
        window_left = t_q - delta_window
        window_right = t_q + delta_window

        while window_start < n_w and timestamps_w[window_start] < window_left:
            window_start += 1

        pointer = window_start
        while pointer < n_w and timestamps_w[pointer] <= window_right:
            deltas_list.append(timestamps_w[pointer] - t_q)
            pointer += 1

    return np.array(deltas_list)


def calculate_differences_numba(
    data: Dict[str, np.ndarray],
    pixels: List[List[int]],
    delta_window: float = 50e3,
    cycle_length: float = 4e9,
) -> Dict[str, np.ndarray]:
    """Ultra-optimized version using Numba JIT."""
    deltas_all = {}
    pixels_left, pixels_right = pixels

    for q in pixels_left:
        for w in pixels_right:
            if w <= q:
                continue

            key = f"{q},{w}"
            timestamps_q = data[f"{q}"]
            timestamps_w = data[f"{w}"]

            if len(timestamps_q) == 0 or len(timestamps_w) == 0:
                deltas_all[key] = np.array([], dtype=np.float64)
                continue

            if not np.all(timestamps_w[:-1] <= timestamps_w[1:]):
                timestamps_w = np.sort(timestamps_w)

            deltas_all[key] = _compute_deltas_numba(
                timestamps_q, timestamps_w, delta_window
            )

    return deltas_all


# ============================================================================
# DIRECT-TO-HISTOGRAM WORKER CLASS
# ============================================================================


class DirectHistogramWorker:
    """
    Process raw data directly to histograms.
    """

    def __init__(self, path: str, common_args: dict):
        self.path = path
        self.common_args = common_args
        self.calibration_loaded = False
        self.calibration_matrix = None
        self.offset_array = None
        self.pixel_to_coords = {}

        # Histogram bins (computed once)
        self.bins = None

        # Accumulated histograms (sum across all files)
        self.histograms = {}

    def load_calibration_once(
        self,
        path_calibration_data: str,
        daughterboard_number: str,
        motherboard_number: str,
        firmware_version: str,
    ):
        """Load calibration data once at startup."""
        if self.calibration_loaded:
            return

        try:
            self.calibration_matrix, self.offset_array = (
                cb.load_calibration_data(
                    path_calibration_data,
                    daughterboard_number,
                    motherboard_number,
                    firmware_version,
                    True,
                )
            )
        except FileNotFoundError:
            raise FileNotFoundError(
                f"Calibration data files not found in {path_calibration_data}. "
                "The analysis cannot proceed without calibration files."
            )

        if self.offset_array is None:
            raise RuntimeError(
                "Offset calibration data could not be loaded. "
                "The analysis cannot proceed without offset calibration."
            )

        self.calibration_loaded = True

    def precompute_pixel_mappings(
        self, pixels: List[List[int]], pix_coor: np.ndarray
    ):
        """Pre-compute pixel-to-TDC mappings."""
        self.pixel_to_coords = {}
        for pixel in [x for sublist in pixels for x in sublist]:
            coords = np.argwhere(pix_coor == pixel)
            if len(coords) > 0:
                tdc, pix = coords[0]
                self.pixel_to_coords[pixel] = (int(tdc), int(pix))

    def extract_pixel_data_vectorized(
        self,
        data_pixels: np.ndarray,
        data_timestamps: np.ndarray,
        pixels: List[List[int]],
        offsets: np.ndarray,
    ) -> Dict[str, np.ndarray]:
        """Extract and calibrate pixel data with vectorized operations."""
        data_selected_pixels = {}

        for pixel in [x for sublist in pixels for x in sublist]:
            if pixel not in self.pixel_to_coords:
                continue

            tdc, pix = self.pixel_to_coords[pixel]

            mask = (data_pixels[tdc] == pix) & (data_timestamps[tdc] >= 0)
            data_cut = data_timestamps[tdc][mask]

            if len(data_cut) == 0:
                data_selected_pixels[f"{pixel}"] = np.array(
                    [], dtype=np.float64
                )
                continue

            if self.calibration_loaded and self.calibration_matrix is not None:
                coarse = (data_cut // 140) * 2500
                fine_idx = data_cut % 140
                fine = self.calibration_matrix[pixel, fine_idx]
                data_cut = coarse + fine + self.offset_array[pixel]
            else:
                data_cut = data_cut * 2500 // 140

            data_cut = data_cut + offsets[mask]
            data_selected_pixels[f"{pixel}"] = data_cut.astype(np.float64)

        return data_selected_pixels

    def initialize_histograms(
        self,
        pixels: List[List[int]],
        range_left: float,
        range_right: float,
    ):
        """
        Initialize histogram bins and storage.

        Called once at start of processing.
        """
        # Compute bins once
        self.bins = np.arange(range_left, range_right, 2500 / 140)
        self.bins = np.append(self.bins, range_right)

        # Initialize histogram storage for each pixel pair
        pixels_left, pixels_right = pixels
        self.histograms = {}

        for q in pixels_left:
            for w in pixels_right:
                if w <= q:
                    continue
                key = f"{q},{w}"
                self.histograms[key] = np.zeros(
                    len(self.bins) - 1, dtype=np.int64
                )

    def accumulate_histograms(
        self,
        delta_ts: Dict[str, np.ndarray],
    ):
        """
        Add timestamp differences to accumulated histograms.

        Called after processing each file.
        """
        for key, deltas in delta_ts.items():
            if len(deltas) > 0:
                hist, _ = np.histogram(deltas, bins=self.bins)
                self.histograms[key] += hist

    def save_histograms(
        self,
        output_dir: str,
        worker_id: int,
        pixels: List[List[int]],
        range_left: float,
        range_right: float,
    ):
        """Save all accumulated histograms as a single .npy file."""
        Path(output_dir).mkdir(parents=True, exist_ok=True)

        # Keys from "q,w" → "q_w" to match the rest of the pipeline;
        # drop empty pairs to keep the file small.
        out = {
            k.replace(",", "_"): {"counts": v, "bins": self.bins}
            for k, v in self.histograms.items()
            if np.sum(v) > 0
        }
        n_saved = len(out)

        output_path = os.path.join(output_dir, f"histograms_{worker_id}.npy")
        np.save(output_path, out)

    def process_to_histograms(
        self,
        path: str,
        pixels: List[int],
        worker_id: int,
        num_of_chunks: int,
        daughterboard_number: str,
        motherboard_number: str,
        firmware_version: str,
        params_dir: str = "/home/kulkoser/LS2_params",
        timestamps: int = 512,
        delta_window: float = 50e3,
        cycle_length: float = None,
        apply_mask: bool = True,
        apply_calibration: bool = True,
        absolute_timestamps: bool = False,
        correct_pix_address: bool = False,
        fresh_run: bool = False,
        range_left: float = -20e3,
        range_right: float = 20e3,
    ):
        """
        Main processing function: raw data → histograms directly!

        No Zarr intermediate step.
        """

        # Parameter validation
        if not isinstance(pixels, list):
            raise TypeError("'pixels' should be a list")
        if not isinstance(firmware_version, str):
            raise TypeError("'firmware_version' should be string")
        if not isinstance(daughterboard_number, str):
            raise TypeError("'daughterboard_number' should be string")

        # Transform pixels
        pixels = utils.pixel_list_transform(pixels)

        # Define output directory
        output_dir = os.path.join(
            path,
            f"histogram_data/{pixels[0][0]}-{pixels[0][-1]}"
            f"x{pixels[-1][0]}-{pixels[-1][-1]}",
        )

        # Fresh run: remove only this worker's output file
        if fresh_run:
            worker_file = os.path.join(
                output_dir, f"histograms_{worker_id}.npy"
            )
            if os.path.exists(worker_file):
                os.remove(worker_file)

        os.chdir(path)

        # Get files and split among workers
        files_all = sorted(glob.glob("*.dat"))
        files_all = np.array_split(files_all, num_of_chunks)
        files_all = files_all[worker_id]

        # Store absolute path to data directory
        data_dir = os.path.abspath(path)

        # Define pixel coordinates
        if firmware_version == "2212s":
            pix_coor = np.arange(256).reshape(4, 64).T
        elif firmware_version == "2212b":
            pix_coor = np.arange(256).reshape(64, 4)
        else:
            raise ValueError("Firmware version not recognized")

        # Apply corrections
        if correct_pix_address:
            pixels = utils.correct_pixels_address(pixels)

        if apply_mask:
            mask = _load_mask(
                daughterboard_number, motherboard_number, Path(params_dir)
            )
            if isinstance(pixels[0], int) and isinstance(pixels[1], int):
                pixels = [pix for pix in pixels if pix not in mask]
            else:
                pixels[0] = [pix for pix in pixels[0] if pix not in mask]
                pixels[1] = [pix for pix in pixels[1] if pix not in mask]

        # Load calibration once
        self.precompute_pixel_mappings(pixels, pix_coor)

        if apply_calibration:
            _cal_dir = str(Path(params_dir) / "calibration_data")
            self.load_calibration_once(
                _cal_dir,
                daughterboard_number,
                motherboard_number,
                firmware_version,
            )

        # ============================================================
        # NEW: Initialize histograms (not Zarr!)
        # ============================================================
        self.initialize_histograms(pixels, range_left, range_right)

        # ============================================================
        # Process files and accumulate histograms
        # ============================================================

        for file_idx, file in enumerate(files_all):

            # Use absolute path for data file
            full_file_path = os.path.join(data_dir, file)

            # Unpack data
            data_pixels, data_timestamps = f_up.unpack_binary_data(
                full_file_path,
                daughterboard_number,
                motherboard_number,
                firmware_version,
                timestamps,
            )

            # Estimate cycle length if needed
            if cycle_length is None:
                cycle_length = int(np.max(data_timestamps * 2500 / 140))

            # Calculate cycle offsets
            number_of_cycles = data_timestamps.size / 64 / timestamps
            offsets = np.repeat(
                np.arange(number_of_cycles, dtype=np.int64)
                * int(cycle_length),
                timestamps,
            )

            # Extract and calibrate pixel data
            data_selected_pixels = self.extract_pixel_data_vectorized(
                data_pixels,
                data_timestamps,
                pixels,
                offsets,
            )

            # Calculate differences
            delta_ts = calculate_differences_numba(
                data_selected_pixels,
                pixels,
                delta_window,
                cycle_length,
            )

            # ============================================================
            # NEW: Accumulate into histograms (not Zarr!)
            # ============================================================
            self.accumulate_histograms(delta_ts)

        # ============================================================
        # Save final histograms
        # ============================================================
        self.save_histograms(
            output_dir, worker_id, pixels, range_left, range_right
        )


# ============================================================================
# MAIN
# ============================================================================


CONFIG_SECTION = "step1_histogram_builder"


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
    sources = [
        _Path(s) for s in sources if s is not None and _Path(s).exists()
    ]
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
        raise KeyError("config.json must contain 'data_folder' or 'data_path'")
    single_worker_path = _os.path.join(_data_root(config), data_folder)

    pixels_list = [
        _parse_range(_cfg(config, "pixels_left")),
        _parse_range(_cfg(config, "pixels_right")),
    ]

    arguments = {
        "pixels": pixels_list,
        "daughterboard_number": _cfg(config, "daughterboard_number"),
        "motherboard_number": _cfg(config, "motherboard_number"),
        "firmware_version": _cfg(config, "firmware_version"),
        "timestamps": int(_cfg(config, "timestamps")),
        "worker_id": env["worker_id"],
        "num_of_chunks": env["num_of_chunks"],
        "delta_window": float(_cfg(config, "delta_window", 50e3)),
        "range_left": float(_cfg(config, "range_left", -20e3)),
        "range_right": float(_cfg(config, "range_right", 20e3)),
        "fresh_run": _to_bool(_cfg(config, "fresh_run", False)),
        "params_dir": _cfg(config, "params_dir", "/home/kulkoser/LS2_params"),
    }

    print("=" * 70)
    print(
        f"DAPLIS: HISTOGRAM BUILDER {env['worker_id']}/"
        f"{env['num_of_chunks'] - 1}"
    )
    print("=" * 70)
    print(f"Data:   {single_worker_path}")
    print(f"Pixels: {_pixel_dirname(config)}")
    print(f"Params: {arguments['params_dir']}")
    print("=" * 70)

    worker = DirectHistogramWorker(single_worker_path, arguments)
    worker.process_to_histograms(single_worker_path, **arguments)

    # The canonical .npy stays in the data folder; copy it to the platform's
    # per-job folder and to the shared batch folder the merger reads.
    pix_dir = _pixel_dirname(config)
    out_npy = _os.path.join(
        single_worker_path,
        "histogram_data",
        pix_dir,
        f"histograms_{env['worker_id']}.npy",
    )
    _route_outputs(
        [out_npy],
        env["local_dir"],
        env["global_dir"],
        _os.path.join("histogram_data", pix_dir),
    )
