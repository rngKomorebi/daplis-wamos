#!/usr/bin/env python3
"""Step 1: raw .dat files -> per-worker delta-t histograms of pixel pairs.

Parallel over .dat files: worker <id> of NUM_WORKERS reads its share of the
files and writes histogram_data/<pixel selection>/histograms_<id>.npy, a
{"q_w": {"counts", "bins"}} dict with one int32 histogram per pair q < w
(delta t = t_w - t_q), and histograms_<id>.meta.json next to it (see
"STEP-1 WORKER FILES" below).
"""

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
import zlib
from pathlib import Path


import numpy as np
from daplis.functions import calibrate as cb
from daplis.functions import utils
from numba import njit

# Words per TDC row and rows per cycle: 64 TDCs plus one row of cycle data.
TDC_ROWS = 65
# Two 32-bit words of absolute timestamp before every cycle, when the
# acquisition was run with absolute timestamps on.
ABS_HEADER_WORDS = 2
# Folder suffix of a dithered run (must match _pixel_dirname)
DITHER_SUFFIX = "_dither"


def _load_mask(daughterboard_number: str, motherboard_number: str, params_dir: Path):
    """Masked pixels from <params_dir>/masks/mask_<db>_<mb>.txt.

    The exact name, not a glob: '*B7d_#2*' would also match the mask of
    board #28.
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


def _peak_rss_mb() -> float:
    """Peak resident memory of this process so far (MB); NaN off Linux."""
    try:
        import resource
    except ImportError:
        return float("nan")
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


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

    def __init__(self, path: str = "", common_args: dict = None):
        # Both arguments are kept for callers of the old signature; the
        # worker takes everything it needs from process_to_histograms.
        self.calibration_loaded = False
        self.calibration_matrix = None
        self.offset_array = None
        self.code_widths = None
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
            self.calibration_matrix, self.offset_array = cb.load_calibration_data(
                path_calibration_data,
                daughterboard_number,
                motherboard_number,
                firmware_version,
                True,
            )
        except FileNotFoundError as exc:
            raise FileNotFoundError(
                f"Calibration data files not found in {path_calibration_data}. "
                "The analysis cannot proceed without calibration files."
            ) from exc

        if self.offset_array is None:
            raise RuntimeError(
                "Offset calibration data could not be loaded. "
                "The analysis cannot proceed without offset calibration."
            )

        # daplis builds every row as cumsum(code counts) / total * 2500, so
        # entry k is the right edge of fine code k in ps; the code covers
        # [entry k-1, entry k), with entry -1 = 0.
        self.code_widths = np.diff(self.calibration_matrix, axis=1, prepend=0.0)
        self.calibration_loaded = True

    def precompute_pixel_mappings(self, pixels: list[list[int]], pix_coor: np.ndarray):
        """Pre-compute pixel-to-TDC mappings."""
        self.pixel_to_coords = {}
        for pixel in [x for sublist in pixels for x in sublist]:
            coords = np.argwhere(pix_coor == pixel)
            if len(coords) > 0:
                tdc, pix = coords[0]
                self.pixel_to_coords[pixel] = (int(tdc), int(pix))

    @staticmethod
    def read_raw(file: str, timestamps: int, absolute_timestamps=None) -> np.ndarray:
        """Raw words as a (cycles, 65, timestamps) view of the file.

        Replaces daplis' unpack_binary_data, which widens the whole file to
        int64 and transposes it (~5x the file size at peak). Here the file
        stays uint32 and each TDC row is decoded on demand. See read_cycles
        for part cycles and the absolute-timestamp header.
        """
        return read_cycles(file, timestamps, absolute_timestamps)

    @staticmethod
    def estimate_cycle_length(raw: np.ndarray) -> int:
        """Largest valid timestamp of the file in ps; 0 if it has none.

        Same value as int(np.max(data_timestamps * 2500 / 140)) on the
        unpacked data, computed one TDC at a time.
        """
        max_ts = -1
        for tdc in range(64):
            row = raw[:, tdc, :].ravel()
            valid = row[row >= 0x80000000]
            if valid.size:
                max_ts = max(max_ts, int((valid & 0xFFFFFFF).max()))
        if max_ts < 0:
            return 0
        return int(np.int64(max_ts) * 2500 / 140)

    def calibrate_codes(self, pixel: int, codes: np.ndarray, rng=None) -> np.ndarray:
        """Times in ps of a pixel's TDC codes, offset included.

        Without ``rng`` every photon of fine code k gets the code's
        calibrated time, the right edge of its interval. With ``rng``
        (dither) it gets a time drawn uniformly inside the interval, where
        a random photon could have arrived: the calibrated times stop being
        a discrete comb, so binning them on the uniform 17.86 ps grid no
        longer makes a 2.5 ns pattern in the delta-t histograms.
        """
        if not (self.calibration_loaded and self.calibration_matrix is not None):
            if rng is not None:
                raise ValueError("dither needs the calibration (code widths)")
            return codes * 2500 // 140
        coarse = (codes // 140) * 2500
        fine_idx = codes % 140
        fine = self.calibration_matrix[pixel, fine_idx]
        if rng is not None:
            fine = fine - rng.random(fine.size) * self.code_widths[pixel, fine_idx]
        return coarse + fine + self.offset_array[pixel]

    def extract_pixel_data(
        self,
        raw: np.ndarray,
        pixels: list[list[int]],
        timestamps: int,
        cycle_spacing: float,
        dither_seed=None,
    ) -> dict[int, np.ndarray]:
        """Calibrated, cycle-offset, sorted timestamps for every pixel.

        Cycle c is shifted by c * cycle_spacing; the spacing is the cycle
        length plus a gap wider than the delta window, so no pair is ever
        formed across a cycle boundary. ``dither_seed`` (a sequence of ints,
        e.g. [file hash, seed]) turns dither on; each pixel draws from its
        own generator seeded with it plus the pixel number, so the result
        does not depend on which other pixels are selected.
        """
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
                    data_selected_pixels[pixel] = np.array([], dtype=np.float64)
                    continue

                data_cut = ts_row[idx]
                # Cycle offset of each hit: cycle index * cycle spacing
                offsets = (idx // timestamps).astype(np.int64) * int(cycle_spacing)

                rng = None
                if dither_seed is not None:
                    rng = np.random.default_rng([*dither_seed, int(pixel)])
                data_cut = self.calibrate_codes(pixel, data_cut, rng)

                data_cut = (data_cut + offsets).astype(np.float64)
                # The sliding window needs sorted input on both sides of a
                # pair; sort once per pixel instead of once per pair.
                if data_cut.size > 1 and not np.all(data_cut[:-1] <= data_cut[1:]):
                    data_cut.sort()
                data_selected_pixels[pixel] = data_cut

        return data_selected_pixels

    def initialize_histograms(
        self,
        pixels: list[list[int]],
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
        n_reversed = 0
        for q in pixels_left:
            for w in pixels_right:
                if w <= q:
                    n_reversed += w < q
                    continue
                self.pair_keys.append(f"{q}_{w}")
                self.pair_index.append((q, w))

        if not self.pair_keys:
            raise ValueError(
                "No pixel pairs: every right pixel is at or below every left "
                "one. Pairs are q < w with q from pixels_left and w from "
                "pixels_right; swap the two groups."
            )
        if n_reversed:
            print(
                f"Note: {n_reversed} combinations with the right pixel below "
                "the left one are left out (pairs are q < w; they belong to "
                "the run with the groups swapped)."
            )

        self.histograms = np.zeros(
            (len(self.pair_keys), len(self.bins) - 1), dtype=np.int32
        )

    def accumulate_histograms(
        self,
        data_selected_pixels: dict[int, np.ndarray],
        window: float,
    ):
        """Bin this file's deltas for every pair into self.histograms."""
        for row, (q, w) in enumerate(self.pair_index):
            ts_q = data_selected_pixels.get(q)
            ts_w = data_selected_pixels.get(w)
            if ts_q is None or ts_w is None or ts_q.size == 0 or ts_w.size == 0:
                continue
            _accumulate_pair(ts_q, ts_w, window, self.bins, self.histograms[row])

        if self.histograms.size and self.histograms.max() > self.COUNT_LIMIT:
            raise OverflowError(
                "A histogram bin passed 2**30 counts in one worker; "
                "run with more workers so each handles fewer files."
            )

    def save_histograms(self, output_dir: str, worker_id: int, meta: dict):
        """Save the histograms as one .npy, then its .meta.json."""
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
        # leaves a truncated histograms_<id>.npy that looks finished. The
        # meta file comes second and records the finished size, so a .npy
        # without a matching meta is never merged.
        output_path = os.path.join(output_dir, f"histograms_{worker_id}.npy")
        tmp_path = output_path + ".part"
        with open(tmp_path, "wb") as fh:
            np.save(fh, out)
        os.replace(tmp_path, output_path)

        meta = dict(meta, n_pairs_nonempty=len(out), created=time.time())
        meta["npy_bytes"] = os.path.getsize(output_path)
        _write_json_atomic(_meta_path(output_dir, worker_id), meta)
        print(f"Saved {len(out)} non-empty pairs to {output_path}")

    @staticmethod
    def estimate_memory_mb(n_pairs: int, n_bins: int, file_bytes: int) -> float:
        """Rough peak for one worker: histograms + one raw file + its hits.

        The histograms count twice: saving pickles a copy of them. Hits are
        float64, at most two per raw uint32 word when every pixel is
        selected; ~300 MB covers the interpreter, numpy and numba.
        """
        hist = n_pairs * n_bins * 4
        return (2 * hist + 3 * file_bytes) / 2**20 + 300

    def process_to_histograms(
        self,
        path: str,
        pixels: list[int],
        worker_id: int,
        num_of_chunks: int,
        daughterboard_number: str,
        motherboard_number: str,
        firmware_version: str,
        params_dir: str,
        timestamps: int = 512,
        delta_window: float = 50e3,
        cycle_length: float = None,
        apply_mask: bool = True,
        apply_calibration: bool = True,
        absolute_timestamps: bool = None,
        correct_pix_address: bool = False,
        fresh_run: bool = False,
        skip_existing: bool = False,
        range_left: float = -20e3,
        range_right: float = 20e3,
        mem_budget_mb: float = None,
        dither: bool = False,
        dither_seed: int = 0,
    ):
        """Main processing function: raw data -> histograms directly.

        ``cycle_length`` (ps) overrides the per-file estimate (the file's
        largest timestamp). ``absolute_timestamps`` None tells the header
        from the file size. ``dither`` spreads every photon uniformly over
        its fine code (see calibrate_codes) and writes to the folder
        <pixels>_dither, so dithered and plain runs never mix; the draws
        are seeded by file name, pixel and ``dither_seed``, so a rerun and
        any split over workers give the same counts. Returns the path of
        the .npy written, or None when ``skip_existing`` found this
        worker's output of the same run.
        """

        # Parameter validation
        if not isinstance(pixels, list):
            raise TypeError("'pixels' should be a list")
        if not isinstance(firmware_version, str):
            raise TypeError("'firmware_version' should be string")
        if not isinstance(daughterboard_number, str):
            raise TypeError("'daughterboard_number' should be string")
        if fresh_run and skip_existing:
            raise ValueError(
                "fresh_run and skip_existing are both true: fresh_run rebuilds "
                "every chunk, skip_existing keeps the finished ones. Pick one."
            )

        # Two groups are sorted and deduplicated here, each on its own, so
        # left stays left whatever the daplis version (left/right decides
        # the sign of every delta t). The folder is named from the groups as
        # configured, before masking: steps 2-5 rebuild it from config.json.
        if len(pixels) == 2 and all(
            isinstance(g, (list, tuple, np.ndarray)) for g in pixels
        ):
            pixels = [sorted({int(p) for p in g}) for g in pixels]
        else:
            pixels = utils.pixel_list_transform(pixels)
        if dither and not apply_calibration:
            raise ValueError("dither needs apply_calibration (the code widths)")
        output_dir = os.path.join(
            path,
            "histogram_data",
            _pixels_tag(pixels[0], pixels[1]) + (DITHER_SUFFIX if dither else ""),
        )

        # Get files and split among workers
        data_dir = os.path.abspath(path)
        files_every = sorted(
            os.path.basename(f) for f in glob.glob(os.path.join(data_dir, "*.dat"))
        )
        if not files_every:
            raise FileNotFoundError(f"No .dat files found in {data_dir}")
        files_all = list(np.array_split(files_every, num_of_chunks)[worker_id])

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
            mask = set(
                _load_mask(daughterboard_number, motherboard_number, Path(params_dir))
            )
            pixels = [[p for p in group if p not in mask] for group in pixels]

        # Deltas outside the histogram range are never counted, so the
        # window only has to reach the range (1 ps of slack for rounding).
        window = min(
            float(delta_window),
            max(abs(range_left), abs(range_right)) + 1.0,
        )

        # Everything that changes the counts. Workers of one run compute the
        # same signature; the mergers use it to keep runs apart.
        settings = {
            "format": _META_FORMAT,
            "data_files": files_every,
            "num_workers": int(num_of_chunks),
            "pixels_left": [int(p) for p in pixels[0]],
            "pixels_right": [int(p) for p in pixels[1]],
            "range": [float(range_left), float(range_right)],
            "window": window,
            "timestamps": int(timestamps),
            "boards": [daughterboard_number, motherboard_number, firmware_version],
            "apply_mask": bool(apply_mask),
            "apply_calibration": bool(apply_calibration),
            "correct_pix_address": bool(correct_pix_address),
            "absolute_timestamps": absolute_timestamps,
            "cycle_length": cycle_length,
            "dither": [bool(dither), int(dither_seed)],
        }
        signature = _run_signature(settings)
        print(f"Step-1 run {signature}: worker {worker_id} of {num_of_chunks}")

        meta_now = _read_meta(_meta_path(output_dir, worker_id))
        if skip_existing and meta_now and meta_now["signature"] == signature:
            if _worker_file_ok(output_dir, worker_id, meta_now):
                print(f"histograms_{worker_id}.npy of this run exists - skipped.")
                return None
        if fresh_run:
            _clear_stale_worker_files(output_dir, worker_id, num_of_chunks, signature)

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
        n_cycles = 0
        empty_files = []
        for file_idx, file in enumerate(files_all):
            t_file = time.time()

            raw = self.read_raw(
                os.path.join(data_dir, file), timestamps, absolute_timestamps
            )
            n_cycles += raw.shape[0]

            # Each file's own largest timestamp, unless the config fixes it;
            # a gap of two windows keeps the cycles apart either way.
            length = cycle_length or self.estimate_cycle_length(raw)
            if length <= 0:
                empty_files.append(file)
            spacing = float(length) + 2.0 * window + 2500.0

            seed = None
            if dither:
                seed = [zlib.crc32(os.path.basename(file).encode()), int(dither_seed)]
            data_selected_pixels = self.extract_pixel_data(
                raw, pixels, timestamps, spacing, seed
            )
            del raw

            self.accumulate_histograms(data_selected_pixels, window)
            del data_selected_pixels

            print(
                f"  [{file_idx + 1}/{len(files_all)}] {file}: "
                f"{time.time() - t_file:.1f} s, "
                f"peak RSS {_peak_rss_mb():.0f} MB"
            )

        print(f"Processed {len(files_all)} files in {time.time() - t_start:.0f} s")
        if empty_files:
            print(
                f"Warning: {len(empty_files)} file(s) hold no valid timestamps: "
                f"{empty_files[:5]}"
            )

        # ============================================================
        # Save final histograms
        # ============================================================
        meta = dict(
            settings,
            signature=signature,
            worker_id=int(worker_id),
            files=[files_all[0], files_all[-1]] if files_all else [],
            n_files=len(files_all),
            n_cycles=int(n_cycles),
            empty_files=empty_files,
        )
        meta.pop("data_files")
        meta["n_data_files"] = len(files_every)
        self.save_histograms(output_dir, worker_id, meta)
        return os.path.join(output_dir, f"histograms_{worker_id}.npy")


def _meta_path(histogram_dir, worker_id):
    return os.path.join(histogram_dir, f"histograms_{worker_id}.meta.json")


def _clear_stale_worker_files(histogram_dir, worker_id, num_workers, signature):
    """fresh_run: delete this worker's files and any that belong to no run
    of this signature (other settings, or ids past this run's worker count).

    Files of other workers of this run are never touched, so workers that
    start at different times cannot delete each other's results.
    """
    if not os.path.isdir(histogram_dir):
        return
    for name in os.listdir(histogram_dir):
        m = _re.match(r"^histograms_(\d+)\.(npy|meta\.json)(\.part)?$", name)
        if not m:
            continue
        k = int(m.group(1))
        if k != worker_id and k < num_workers:
            meta = _read_meta(_meta_path(histogram_dir, k))
            if meta is None or meta.get("signature") == signature:
                continue
        try:
            os.remove(os.path.join(histogram_dir, name))
            print(f"fresh_run: removed {name}")
        except OSError:
            pass


# ============================================================================
# MAIN
# ============================================================================


CONFIG_SECTION = "step1_histogram_builder"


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


def _optional_bool(v):
    """None/'auto' -> None, otherwise _to_bool."""
    if v is None or str(v).strip().lower() in ("", "auto", "none"):
        return None
    return _to_bool(v)


if __name__ == "__main__":
    env = _platform_env()
    config = _load_config(env["script_dir"])

    single_worker_path = _data_path(config)
    params_dir = _cfg(config, "params_dir")
    if not params_dir:
        raise KeyError("config.json must set 'params_dir' (masks, calibration)")

    pixels_list = [
        _parse_range(_cfg(config, "pixels_left")),
        _parse_range(_cfg(config, "pixels_right")),
    ]
    cycle_length = _cfg(config, "cycle_length", None)

    arguments = {
        "pixels": pixels_list,
        "daughterboard_number": _cfg(config, "daughterboard_number"),
        "motherboard_number": _cfg(config, "motherboard_number"),
        "firmware_version": _cfg(config, "firmware_version"),
        "params_dir": params_dir,
        "timestamps": int(_cfg(config, "timestamps")),
        "worker_id": env["worker_id"],
        "num_of_chunks": env["num_of_chunks"],
        "delta_window": float(_cfg(config, "delta_window", 50e3)),
        "range_left": float(_cfg(config, "range_left", -20e3)),
        "range_right": float(_cfg(config, "range_right", 20e3)),
        "cycle_length": float(cycle_length) if cycle_length else None,
        "absolute_timestamps": _optional_bool(_cfg(config, "absolute_timestamps")),
        "fresh_run": _to_bool(_cfg(config, "fresh_run", False)),
        "skip_existing": _to_bool(_cfg(config, "skip_existing", False)),
        "mem_budget_mb": float(_cfg(config, "mem_budget_gb", 3.5)) * 1024,
        "dither": _to_bool(_cfg(config, "dither", False)),
        "dither_seed": int(_cfg(config, "dither_seed", 0)),
    }
    # Every step finds the folder from 'dither', so it must sit where every
    # step reads it, not in this step's own section.
    own = config.get(CONFIG_SECTION) or {}
    if "dither" in own or "dither_seed" in own:
        raise KeyError(
            "Set 'dither' (and 'dither_seed') in 'common', not in "
            f"'{CONFIG_SECTION}': steps 2-5 read it to find the folder."
        )

    pix_dir = _pixel_dirname(config)
    print("=" * 70)
    print(f"DAPLIS: HISTOGRAM BUILDER {env['worker_id']}/{env['num_of_chunks'] - 1}")
    print("=" * 70)
    print(f"Data:   {single_worker_path}")
    print(f"Pixels: {pix_dir}")
    print(f"Params: {params_dir}")
    if arguments["skip_existing"]:
        print("Mode:   skip_existing - finished workers of this run exit at once")
    print("=" * 70)

    worker = DirectHistogramWorker()
    out_npy = worker.process_to_histograms(single_worker_path, **arguments)
    if out_npy is None:
        _sys.exit(0)

    # The canonical .npy stays in the data folder; copy it and its meta file
    # to the platform's per-job folder and to the batch export folder.
    _route_outputs(
        [out_npy, out_npy[: -len(".npy")] + ".meta.json"],
        env["local_dir"],
        env["global_dir"],
        _os.path.join("histogram_data", pix_dir),
    )
    print(f"Peak RSS: {_peak_rss_mb():.0f} MB")
