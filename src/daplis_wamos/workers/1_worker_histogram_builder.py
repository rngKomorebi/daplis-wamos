#!/usr/bin/env python3

import os

# One worker = one requested CPU. Without these, numpy/scipy/numba start a
# thread per core of the node and oversubscribe it.
for _var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMBA_NUM_THREADS",
):
    os.environ.setdefault(_var, "1")

import glob
import math
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
from daplis.functions import calibrate as cb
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


def _peak_rss_mb() -> float:
    """Peak resident memory of this process so far (MB); NaN off Linux."""
    try:
        import resource
    except ImportError:
        return float("nan")
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


# ============================================================================
# DELTAS STRAIGHT INTO THE HISTOGRAM
# ============================================================================
# The old path built one array of deltas per pair (all pairs of a file held
# at once), then ran np.histogram on each. Here every delta is binned the
# moment it is computed, so no delta array exists.


@njit
def _accumulate_pair(ts_q, ts_w, window, edges, hist_row):
    """Bin every ts_w - ts_q with |ts_w - ts_q| <= window into hist_row.

    Both inputs must be sorted. Bin semantics are np.histogram's: half-open
    [edges[k], edges[k+1]), last bin closed, values outside dropped.
    """
    n_w = ts_w.size
    n_bins = edges.size - 1
    e_first = edges[0]
    e_last = edges[-1]
    bw = edges[1] - edges[0]
    start = 0

    for i in range(ts_q.size):
        t_q = ts_q[i]
        window_left = t_q - window
        window_right = t_q + window

        while start < n_w and ts_w[start] < window_left:
            start += 1

        p = start
        while p < n_w and ts_w[p] <= window_right:
            d = ts_w[p] - t_q
            p += 1
            if d < e_first or d > e_last:
                continue
            # Arithmetic guess, then settle against the real edges so the
            # result matches np.histogram bit for bit.
            k = int(math.floor((d - e_first) / bw))
            if k < 0:
                k = 0
            elif k > n_bins - 1:
                k = n_bins - 1
            while k > 0 and d < edges[k]:
                k -= 1
            while k < n_bins - 1 and d >= edges[k + 1]:
                k += 1
            hist_row[k] += 1


# ============================================================================
# DIRECT-TO-HISTOGRAM WORKER CLASS
# ============================================================================


class DirectHistogramWorker:
    """
    Process raw data directly to histograms.
    """

    # Per-worker counts are int32; stop well before they could wrap.
    COUNT_LIMIT = 2**30

    def __init__(self, path: str, common_args: dict):
        self.path = path
        self.common_args = common_args
        self.calibration_loaded = False
        self.calibration_matrix = None
        self.offset_array = None
        self.pixel_to_coords = {}

        # Histogram bins (computed once)
        self.bins = None

        # Accumulated histograms: one row per pair in self.pair_keys
        self.pair_keys = []
        self.pair_index = []
        self.histograms = None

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

    @staticmethod
    def read_raw(file: str, timestamps: int) -> np.ndarray:
        """Raw words as a (cycles, 65, timestamps) view of the file.

        Replaces daplis' unpack_binary_data, which widens the whole file to
        int64 and transposes it (~5x the file size at peak). Here the file
        stays uint32 and each TDC row is decoded on demand.
        """
        raw = np.fromfile(file, dtype=np.uint32)
        cycles = raw.size // (timestamps * 65)
        return raw.reshape(cycles, 65, timestamps)

    @staticmethod
    def estimate_cycle_length(raw: np.ndarray) -> int:
        """Largest valid timestamp of the file in ps — the old estimate.

        Same value as int(np.max(data_timestamps * 2500 / 140)) on the
        unpacked data, computed one TDC at a time.
        """
        max_ts = -1
        for tdc in range(64):
            row = raw[:, tdc, :].ravel()
            valid = row[row >= 0x80000000]
            if valid.size:
                max_ts = max(max_ts, int((valid & 0xFFFFFFF).max()))
        return int(np.int64(max_ts) * 2500 / 140)

    def extract_pixel_data(
        self,
        raw: np.ndarray,
        pixels: List[List[int]],
        timestamps: int,
        cycle_length: float,
    ) -> Dict[int, np.ndarray]:
        """Calibrated, cycle-offset, sorted timestamps for every pixel."""
        data_selected_pixels = {}

        by_tdc = {}
        for pixel in sorted({x for sublist in pixels for x in sublist}):
            if pixel in self.pixel_to_coords:
                tdc, pix = self.pixel_to_coords[pixel]
                by_tdc.setdefault(tdc, []).append((pixel, pix))

        for tdc, members in by_tdc.items():
            row = raw[:, tdc, :].ravel()
            valid = row >= 0x80000000
            pix_in_tdc = (row >> 28) & 0x3
            ts_row = (row & 0xFFFFFFF).astype(np.int64)

            for pixel, pix in members:
                idx = np.flatnonzero(valid & (pix_in_tdc == pix))
                if idx.size == 0:
                    data_selected_pixels[pixel] = np.array(
                        [], dtype=np.float64
                    )
                    continue

                data_cut = ts_row[idx]
                # Cycle offset of each hit: cycle index * cycle length
                offsets = (idx // timestamps).astype(np.int64) * int(
                    cycle_length
                )

                if (
                    self.calibration_loaded
                    and self.calibration_matrix is not None
                ):
                    coarse = (data_cut // 140) * 2500
                    fine_idx = data_cut % 140
                    fine = self.calibration_matrix[pixel, fine_idx]
                    data_cut = coarse + fine + self.offset_array[pixel]
                else:
                    data_cut = data_cut * 2500 // 140

                data_cut = (data_cut + offsets).astype(np.float64)
                # The sliding window needs sorted input on both sides of a
                # pair; sort once per pixel instead of once per pair.
                if data_cut.size > 1 and not np.all(
                    data_cut[:-1] <= data_cut[1:]
                ):
                    data_cut.sort()
                data_selected_pixels[pixel] = data_cut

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

        pixels_left, pixels_right = pixels
        self.pair_keys = []
        self.pair_index = []
        for q in pixels_left:
            for w in pixels_right:
                if w <= q:
                    continue
                self.pair_keys.append(f"{q}_{w}")
                self.pair_index.append((q, w))

        self.histograms = np.zeros(
            (len(self.pair_keys), len(self.bins) - 1), dtype=np.int32
        )

    def accumulate_histograms(
        self,
        data_selected_pixels: Dict[int, np.ndarray],
        window: float,
    ):
        """Bin this file's deltas for every pair into self.histograms."""
        for row, (q, w) in enumerate(self.pair_index):
            ts_q = data_selected_pixels.get(q)
            ts_w = data_selected_pixels.get(w)
            if ts_q is None or ts_w is None or ts_q.size == 0 or ts_w.size == 0:
                continue
            _accumulate_pair(
                ts_q, ts_w, window, self.bins, self.histograms[row]
            )

        if self.histograms.size and self.histograms.max() > self.COUNT_LIMIT:
            raise OverflowError(
                "A histogram bin passed 2**30 counts in one worker; "
                "run with more workers so each handles fewer files."
            )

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

        # Same {"q_w": {"counts", "bins"}} layout as before, empty pairs
        # dropped. Counts are int32 (half the old size); the merge steps
        # widen to int64 when summing workers.
        out = {
            key: {"counts": self.histograms[row], "bins": self.bins}
            for row, key in enumerate(self.pair_keys)
            if self.histograms[row].any()
        }

        # Write to a side file and rename, so a job killed mid-write never
        # leaves a truncated histograms_<id>.npy that looks finished (to the
        # mergers or to skip_existing).
        output_path = os.path.join(output_dir, f"histograms_{worker_id}.npy")
        tmp_path = output_path + ".part"
        with open(tmp_path, "wb") as fh:
            np.save(fh, out)
        os.replace(tmp_path, output_path)
        print(f"Saved {len(out)} non-empty pairs to {output_path}")

    @staticmethod
    def estimate_memory_mb(
        n_pairs: int, n_bins: int, file_bytes: int
    ) -> float:
        """Rough peak for one worker: histograms + one raw file + its hits.

        Hits are float64, at most two per raw uint32 word when every pixel
        is selected; ~300 MB covers the interpreter, numpy and numba.
        """
        hist = n_pairs * n_bins * 4
        return (hist + 3 * file_bytes) / 2**20 + 300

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
        mem_budget_mb: float = None,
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

        # Name the output folder from the pixels as given (config order),
        # before the transform: daplis<=1.5.0's pixel_list_transform sorts
        # the two groups and can swap them (e.g. 0-255 / 0-50 -> 0-50x0-255),
        # which breaks the folder name steps 2-4 rebuild from the config.
        output_dir = os.path.join(
            path,
            "histogram_data",
            f"{pixels[0][0]}-{pixels[0][-1]}x{pixels[-1][0]}-{pixels[-1][-1]}",
        )

        # Transform pixels. Two groups are sorted and deduplicated here,
        # each on its own, so left stays left whatever the daplis version
        # (left/right decides the sign of every delta t).
        if len(pixels) == 2 and all(
            isinstance(g, (list, tuple, np.ndarray)) for g in pixels
        ):
            pixels = [sorted({int(p) for p in g}) for g in pixels]
        else:
            pixels = utils.pixel_list_transform(pixels)

        # Fresh run: remove only this worker's output file
        if fresh_run:
            worker_file = os.path.join(
                output_dir, f"histograms_{worker_id}.npy"
            )
            if os.path.exists(worker_file):
                os.remove(worker_file)

        # Get files and split among workers
        data_dir = os.path.abspath(path)
        files_all = sorted(
            os.path.basename(f)
            for f in glob.glob(os.path.join(data_dir, "*.dat"))
        )
        files_all = np.array_split(files_all, num_of_chunks)
        files_all = files_all[worker_id]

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

        self.precompute_pixel_mappings(pixels, pix_coor)
        self.initialize_histograms(pixels, range_left, range_right)

        # Check the memory bill before touching any data
        file_bytes = max(
            (os.path.getsize(os.path.join(data_dir, f)) for f in files_all),
            default=0,
        )
        est_mb = self.estimate_memory_mb(
            len(self.pair_keys), len(self.bins) - 1, file_bytes
        )
        print(
            f"Pairs: {len(self.pair_keys)}  bins: {len(self.bins) - 1}  "
            f"files: {len(files_all)}  "
            f"estimated peak: {est_mb:.0f} MB"
        )
        if mem_budget_mb and est_mb > mem_budget_mb:
            raise MemoryError(
                f"Estimated peak {est_mb:.0f} MB exceeds the {mem_budget_mb:.0f} MB "
                "budget. Narrow pixels_right, or range_left/range_right "
                "(histogram size scales with both)."
            )

        # Deltas outside the histogram range are never counted, so the
        # window only has to reach the range (1 ps of slack for rounding).
        window = min(
            float(delta_window),
            max(abs(range_left), abs(range_right)) + 1.0,
        )

        # Load calibration once
        if apply_calibration:
            _cal_dir = str(Path(params_dir) / "calibration_data")
            self.load_calibration_once(
                _cal_dir,
                daughterboard_number,
                motherboard_number,
                firmware_version,
            )

        # ============================================================
        # Process files and accumulate histograms
        # ============================================================
        t_start = time.time()
        for file_idx, file in enumerate(files_all):
            t_file = time.time()

            raw = self.read_raw(os.path.join(data_dir, file), timestamps)

            # Estimate cycle length if needed (from the first file)
            if cycle_length is None:
                cycle_length = self.estimate_cycle_length(raw)

            data_selected_pixels = self.extract_pixel_data(
                raw, pixels, timestamps, cycle_length
            )
            del raw

            self.accumulate_histograms(data_selected_pixels, window)
            del data_selected_pixels

            print(
                f"  [{file_idx + 1}/{len(files_all)}] {file}: "
                f"{time.time() - t_file:.1f} s, "
                f"peak RSS {_peak_rss_mb():.0f} MB"
            )

        print(
            f"Processed {len(files_all)} files in {time.time() - t_start:.0f} s"
        )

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


def _is_complete_npy(path):
    """True if ``path`` exists and starts with a readable .npy header.

    Files are written atomically (see save_histograms), so a present file is
    a finished one; the header check only catches empty or truncated files
    left by older versions of this script.
    """
    try:
        with open(path, "rb") as fh:
            np.lib.format.read_magic(fh)
        return True
    except (OSError, ValueError):
        return False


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

    fresh_run = _to_bool(_cfg(config, "fresh_run", False))
    skip_existing = _to_bool(_cfg(config, "skip_existing", False))
    if fresh_run and skip_existing:
        raise ValueError(
            "fresh_run and skip_existing are both true: fresh_run rebuilds "
            "every chunk, skip_existing keeps the finished ones. Pick one."
        )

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
        "fresh_run": fresh_run,
        "params_dir": _cfg(config, "params_dir", "/home/kulkoser/LS2_params"),
        "mem_budget_mb": float(_cfg(config, "mem_budget_gb", 3.5)) * 1024,
    }

    pix_dir = _pixel_dirname(config)
    out_npy = _os.path.join(
        single_worker_path,
        "histogram_data",
        pix_dir,
        f"histograms_{env['worker_id']}.npy",
    )

    print("=" * 70)
    print(
        f"DAPLIS: HISTOGRAM BUILDER {env['worker_id']}/"
        f"{env['num_of_chunks'] - 1}"
    )
    print("=" * 70)
    print(f"Data:   {single_worker_path}")
    print(f"Pixels: {pix_dir}")
    print(f"Params: {arguments['params_dir']}")
    if skip_existing:
        print("Mode:   skip_existing — finished workers exit without work")
    print("=" * 70)

    # Rerun of failed workers: same NUM_WORKERS as the original run, so each
    # worker gets the same .dat files; the finished ones stop here.
    if skip_existing and _is_complete_npy(out_npy):
        print(f"{out_npy} already exists — skipped.")
        _sys.exit(0)

    worker = DirectHistogramWorker(single_worker_path, arguments)
    worker.process_to_histograms(single_worker_path, **arguments)

    # The canonical .npy stays in the data folder; copy it to the platform's
    # per-job folder and to the shared batch folder the merger reads.
    _route_outputs(
        [out_npy],
        env["local_dir"],
        env["global_dir"],
        _os.path.join("histogram_data", pix_dir),
    )
    print(f"Peak RSS: {_peak_rss_mb():.0f} MB")
