#!/usr/bin/env python3
"""
Histogram Analysis Worker — lmfit
===================================
Same pipeline as histogram_analysis_worker.py but uses lmfit instead of
scipy curve_fit. Key differences:

  - Bounded fit parameters (mu_guess ± mu_window, sigma_min/max) — more
    robust for batch processing of noisy pairs
  - Poisson weights derived from raw counts before normalization
  - Saves 3 files per pair into results/delta_t_lmfit/:
      {pix1}_{pix2}_corrected.png      — histogram
      {pix1}_{pix2}_lmfit.png          — fit plot
      {pix1}_{pix2}_fit_summary.pkl    — small dict with all fit scalars
                                         and x_fit/residuals arrays

The fit_summary.pkl is intentionally kept small (no Figure objects).
After downloading all summaries you can build a full 65k-pair DataFrame
in one pass without touching the PNGs.

Resume check is based on fit_summary.pkl presence — if the histogram was
plotted but the fit failed, the pair is retried on resubmit.
"""
import os

# One worker = one requested CPU. Without these, numpy/scipy start a thread
# per core of the node and oversubscribe it.
for _var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMBA_NUM_THREADS",
):
    os.environ.setdefault(_var, "1")

import argparse
import pickle
from pathlib import Path
import json
import sys
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg as _FigureCanvasAgg
from matplotlib.figure import Figure as _Figure
import shutil
from collections.abc import Mapping


class _MergedRows(Mapping):
    """Read-only {label: {"counts", "bins"}} over step 2's 2-D sidecar."""

    def __init__(self, counts, labels, bins):
        self._counts = counts
        self._row = {label: i for i, label in enumerate(labels)}
        self._bins = bins

    def __getitem__(self, label):
        return {
            "counts": np.asarray(self._counts[self._row[label]]),
            "bins": self._bins,
        }

    def __iter__(self):
        return iter(self._row)

    def __len__(self):
        return len(self._row)


def _open_merged(path):
    """Step 2's merged histograms as {label: {"counts", "bins"}}.

    Uses the memory-mapped sidecar (<stem>.counts.npy + <stem>.index.npz)
    when it is at least as new as the dict, so a worker reads only the rows
    it touches; otherwise unpickles the whole dict as before.
    """
    path = Path(path)
    stem = str(path.with_suffix(""))
    counts_path = Path(stem + ".counts.npy")
    index_path = Path(stem + ".index.npz")
    if (
        counts_path.exists()
        and index_path.exists()
        and counts_path.stat().st_mtime >= path.stat().st_mtime
    ):
        index = np.load(str(index_path))
        labels = [str(x) for x in index["pair_labels"]]
        return _MergedRows(
            np.load(str(counts_path), mmap_mode="r"), labels, index["bins"]
        )
    return np.load(str(path), allow_pickle=True).item()


def _gaussian_bckg(x, C, mu, sigma, bckg):
    return C * np.exp(-((x - mu) ** 2) / (2.0 * sigma**2)) + bckg


def run_analysis(
    npz_path: str,
    worker_id: int,
    num_of_chunks: int,
    range_left: float,
    range_right: float,
    coarse_factor: int,
    fit_range_left: float,
    fit_range_right: float,
    normalize: bool,
    correct_histogram: bool,
    mu_guess: float,
    mu_window: float,
    sigma_min: float,
    sigma_max: float,
    c_window: float = 10.0,
    rewrite: bool = False,
    local_dir: str = None,
    global_dir: str = None,
):
    import lmfit

    npz_path = Path(npz_path)
    data_dir = npz_path.parent

    print("=" * 70)
    print(f"HISTOGRAM ANALYSIS WORKER (lmfit) {worker_id}/{num_of_chunks - 1}")
    print("=" * 70)
    print(f"NPZ:        {npz_path}")
    print(f"Output:     {data_dir}/results/fits/lmfit/")
    print(f"mu_guess:   {mu_guess} ps  window: ±{mu_window} ps")
    print(f"sigma:      [{sigma_min}, {sigma_max}] ps")
    print(f"contrast:   ±{c_window}% of background")
    print(f"Normalize:  {normalize}  Correction: {correct_histogram}")
    print("=" * 70)

    # ------------------------------------------------------------------ load
    
    # Load the DAPLIS Phase 2 dictionary format
    try:
        data = _open_merged(npz_path)
    except Exception as e:
        print(f"Worker {worker_id}: CRITICAL ERROR loading merged data: {e}")
        return
        
    pair_labels = list(data.keys())

    if not pair_labels:
        print(f"Worker {worker_id}: No data found in file.")
        return

    # Extract bins from the first pair (they are identical across all pairs)
    bins = np.array(data[pair_labels[0]]["bins"])
    
    chunks = np.array_split(pair_labels, num_of_chunks)
    my_pairs = chunks[worker_id]

    if len(my_pairs) == 0:
        print(f"Worker {worker_id}: No pairs assigned (Empty Chunk). Exiting safely.")
        return

    # ------------------------------------------------------------------ setup
    out_dir = data_dir / "results" / "fits" / "lmfit"
    out_dir.mkdir(parents=True, exist_ok=True)

    bin_centers = 0.5 * (bins[:-1] + bins[1:])
    bw = float(bins[1] - bins[0])

    # Pre-compute window masks once — constant across all pairs
    window_ps = 2500.0
    win_bins = max(1, int(round(window_ps / bw)))
    window_masks = []
    for start in np.arange(-20000.0, 20000.0, window_ps):
        if start <= mu_guess < start + window_ps:
            window_masks.append(None)
        else:
            window_masks.append(
                (bin_centers >= start) & (bin_centers < start + window_ps)
            )

    # lmfit model (defined once, reused for all pairs)
    lm_model = lmfit.Model(_gaussian_bckg)

    print(f"Worker {worker_id}: {len(my_pairs)} pairs assigned.")

    n_done = n_skipped = n_fit_failed = 0

    for label in my_pairs:
        pix1, pix2 = (int(x) for x in label.split("_"))
        fig_name = f"{pix1}_{pix2}"

        # Resume: fit_summary.pkl marks a fully completed pair
        if not rewrite and (out_dir / f"{fig_name}_fit_summary.pkl").exists():
            n_skipped += 1
            continue

        counts = data[label]["counts"].astype(np.float64)

        if counts.sum() == 0:
            n_skipped += 1
            continue

        # -------------------------------------------------------------- correction
        if correct_histogram:
            correction_rows = []
            for wmask in window_masks:
                if wmask is None:
                    continue
                counts_cut = counts[wmask]
                if counts_cut.size == win_bins and counts_cut.size > 0:
                    med = np.median(counts_cut)
                    with np.errstate(divide="ignore", invalid="ignore"):
                        r = med / counts_cut
                        r[~np.isfinite(r)] = 0.0
                    correction_rows.append(r)
            if correction_rows:
                corr = np.mean(np.vstack(correction_rows), axis=0)
                nblocks = counts.size // win_bins
                if nblocks > 0:
                    head = counts[: nblocks * win_bins].reshape(
                        nblocks, win_bins
                    )
                    tail = counts[nblocks * win_bins :]
                    counts = np.concatenate([(head * corr).reshape(-1), tail])

        shifted_centers = bin_centers.copy()

        # -------------------------------------------------------------- normalize
        # Keep raw counts for Poisson weights before normalizing
        counts_raw = counts.copy()
        norm_median = 1.0
        if normalize:
            pos = counts[counts > 0]
            norm_median = np.median(pos) if pos.size > 0 else np.median(counts)
            if norm_median > 0:
                counts /= norm_median

        # -------------------------------------------------------------- coarse binning
        if coarse_factor > 1:
            n = (counts.size // coarse_factor) * coarse_factor
            coarse_counts = np.add.reduceat(
                counts[:n], np.arange(0, n, coarse_factor)
            )
            coarse_centers = (
                np.add.reduceat(
                    shifted_centers[:n], np.arange(0, n, coarse_factor)
                )
                / coarse_factor
            )
            bar_width = bw * coarse_factor
        else:
            coarse_counts = counts
            coarse_centers = shifted_centers
            bar_width = bw

        # -------------------------------------------------------------- histogram plot
        fig = _Figure(figsize=(16, 10))
        fig.subplots_adjust(top=0.94, right=0.93)
        _FigureCanvasAgg(fig)
        ax = fig.add_subplot(111)
        ax.bar(
            coarse_centers,
            coarse_counts,
            width=bar_width,
            color="teal",
            align="center",
        )
        ax.set_xlabel(r"$\Delta t$ (ps)", fontsize=30)
        ax.set_ylabel("Counts (-)", fontsize=30)
        ax.set_title(f"Pixels {pix1},{pix2}", fontsize=30)
        ax.tick_params(labelsize=30)
        ax.set_xlim(range_left, range_right)
        fig.savefig(str(out_dir / f"{fig_name}_corrected.png"))
        fig.clear()
        
        # -------------------------------------------------------------- PLATFORM ROUTING (PART 1)
        src_hist = out_dir / f"{fig_name}_corrected.png"
        if local_dir:
            shutil.copy2(src_hist, Path(local_dir) / f"{fig_name}_corrected.png")
        if global_dir:
            global_target = Path(global_dir) / "results" / "fits" / "lmfit"
            global_target.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_hist, global_target / f"{fig_name}_corrected.png")
        # --------------------------------------------------------------

        del fig, ax, coarse_counts, coarse_centers

        # -------------------------------------------------------------- fit prep
        mask_fit = (shifted_centers >= fit_range_left) & (
            shifted_centers <= fit_range_right
        )
        x_fit = shifted_centers[mask_fit]
        y_fit = counts[mask_fit]
        raw_fit = counts_raw[mask_fit]

        # Display-window slice — coarse-factored to match the fit plot
        mask_disp = (shifted_centers >= range_left) & (
            shifted_centers <= range_right
        )
        x_disp = shifted_centers[mask_disp]
        y_disp = counts[mask_disp]
        del counts, counts_raw, shifted_centers

        if coarse_factor > 1:
            nd = (y_disp.size // coarse_factor) * coarse_factor
            y_disp = np.add.reduceat(y_disp[:nd], np.arange(0, nd, coarse_factor)) / coarse_factor
            x_disp = np.add.reduceat(x_disp[:nd], np.arange(0, nd, coarse_factor)) / coarse_factor

        if x_fit.size == 0 or y_fit.size == 0:
            n_done += 1
            continue

        if coarse_factor > 1:
            m = (y_fit.size // coarse_factor) * coarse_factor
            x_fit = x_fit[:m]
            y_fit = y_fit[:m]
            raw_fit = raw_fit[:m]
            y_fit = (
                np.add.reduceat(y_fit, np.arange(0, m, coarse_factor))
                / coarse_factor
            )
            raw_fit = np.add.reduceat(raw_fit, np.arange(0, m, coarse_factor))
            x_fit = (
                np.add.reduceat(x_fit, np.arange(0, m, coarse_factor))
                / coarse_factor
            )

        # Poisson weights from raw (pre-normalization) counts
        with np.errstate(divide="ignore", invalid="ignore"):
            fit_weights = np.where(
                raw_fit > 0,
                coarse_factor * norm_median / np.sqrt(raw_fit),
                0.0,
            )
        del raw_fit

        # -------------------------------------------------------------- lmfit
        bckg_est = float(np.median(y_fit))
        _search = (x_fit >= mu_guess - mu_window) & (x_fit <= mu_guess + mu_window)
        mu_init = (
            float(x_fit[_search][np.argmax(y_fit[_search])])
            if _search.any()
            else mu_guess
        )
        c_frac = c_window / 100.0
        c_bound = bckg_est * c_frac
        params = lm_model.make_params(
            C=dict(value=bckg_est * (c_frac * 0.5), min=-c_bound, max=c_bound),
            mu=dict(
                value=mu_init,
                min=mu_guess - mu_window,
                max=mu_guess + mu_window,
            ),
            sigma=dict(
                value=0.5 * (sigma_min + sigma_max),
                min=sigma_min,
                max=sigma_max,
            ),
            bckg=dict(value=bckg_est, min=0.0),
        )

        try:
            result = lm_model.fit(
                y_fit, params, x=x_fit, weights=fit_weights, max_nfev=200
            )
        except Exception as exc:
            print(f"Worker {worker_id}: Could not fit ({pix1},{pix2}): {exc}")
            n_fit_failed += 1
            n_done += 1
            continue

        p = result.params
        bckg_val = p["bckg"].value
        bckg_err = p["bckg"].stderr or np.nan
        _bckg_safe = bckg_val if bckg_val > 0 else 1.0
        C_val = p["C"].value / _bckg_safe * 100.0
        C_err = (p["C"].stderr or np.nan) / _bckg_safe * 100.0
        mu_val = p["mu"].value
        mu_err = p["mu"].stderr or np.nan
        sig_val = p["sigma"].value
        sig_err = p["sigma"].stderr or np.nan
        SNR = p["C"].value / np.sqrt(bckg_val) if bckg_val > 0 else np.nan
        residuals = y_fit - result.best_fit
        residuals_disp = y_disp - _gaussian_bckg(
            x_disp, p["C"].value, mu_val, sig_val, bckg_val
        )

        # -------------------------------------------------------------- fit_summary.pkl
        summary = {
            "params": {
                "C": C_val,
                "C_err": C_err,
                "mu": mu_val,
                "mu_err": mu_err,
                "sigma": sig_val,
                "sigma_err": sig_err,
                "bckg": bckg_val,
                "bckg_err": bckg_err,
                "chi2red": result.redchi,
                "nfree": result.nfree,
                "SNR": SNR,
            },
            "arrays": {
                "x_fit": x_fit.copy(),
                "residuals": residuals,
                "x_display": x_disp,
                "y_display": y_disp,
                "residuals_display": residuals_disp,
            },
        }
        with open(out_dir / f"{fig_name}_fit_summary.pkl", "wb") as f:
            pickle.dump(summary, f)

        # -------------------------------------------------------------- fit plot
        fig_fit = _Figure(figsize=(16, 10))
        fig_fit.subplots_adjust(top=0.94, right=0.93)
        _FigureCanvasAgg(fig_fit)
        ax_fit = fig_fit.add_subplot(111)
        ax_fit.plot(x_disp, y_disp, color="rebeccapurple")
        ax_fit.plot(
            x_disp,
            _gaussian_bckg(x_disp, p["C"].value, mu_val, sig_val, bckg_val),
            color="darkorange",
        )
        ax_fit.set_xlabel(r"$\Delta$t (ps)", fontsize=30)
        ax_fit.set_ylabel("# of coincidences (-)", fontsize=30)
        ax_fit.set_title(f"Pixels {pix1},{pix2}", fontsize=30)
        ax_fit.tick_params(labelsize=30)
        ax_fit.set_xlim(range_left, range_right)
        ax_fit.text(
            0.7,
            0.1,
            f"$\\sigma$: ({sig_val:.0f}±{sig_err:.0f}) ps\n"
            f"$\\mu$: ({mu_val:.0f}±{mu_err:.0f}) ps\n"
            f"C: ({C_val:.1f}±{C_err:.1f}) %\n"
            f"SNR: {SNR:.0f} σ",
            transform=ax_fit.transAxes,
            bbox={"edgecolor": "black", "facecolor": "white"},
            fontsize=30,
        )
        fig_fit.savefig(str(out_dir / f"{fig_name}_lmfit.png"))
        fig_fit.clear()
        
        # -------------------------------------------------------------- PLATFORM ROUTING (PART 2)
        files_to_route = [f"{fig_name}_lmfit.png", f"{fig_name}_fit_summary.pkl"]
        for fname in files_to_route:
            src_file = out_dir / fname
            if local_dir:
                shutil.copy2(src_file, Path(local_dir) / fname)
            if global_dir:
                shutil.copy2(src_file, global_target / fname)
        # --------------------------------------------------------------

        del fig_fit, ax_fit, result, x_fit, y_fit, fit_weights, residuals
        del x_disp, y_disp, residuals_disp

        n_done += 1

    print(
        f"Worker {worker_id}: Complete — "
        f"processed={n_done}, skipped={n_skipped}, fit_failed={n_fit_failed}"
    )


# ============================================================================
# MAIN
# ============================================================================


CONFIG_SECTION = "step3_fit_lmfit"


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

    # Step 2 writes histograms_merged_0.npy next to the per-worker files.
    merged_path = _os.path.join(
        _histogram_dir(config),
        "merged_histogram_data",
        "histograms_merged_0.npy",
    )

    if not _os.path.exists(merged_path):
        print(f"CRITICAL ERROR: Merged data file not found at {merged_path}")
        print("Ensure step 2 (2_worker_merger.py) has completed successfully.")
        _sys.exit(1)

    run_analysis(
        npz_path=merged_path,
        worker_id=env["worker_id"],
        num_of_chunks=env["num_of_chunks"],
        range_left=float(_cfg(config, "range_left", -20000.0)),
        range_right=float(_cfg(config, "range_right", 20000.0)),
        coarse_factor=int(_cfg(config, "coarse_factor", 1)),
        fit_range_left=float(_cfg(config, "fit_range_left", -3000.0)),
        fit_range_right=float(_cfg(config, "fit_range_right", 3000.0)),
        normalize=_to_bool(_cfg(config, "normalize", True)),
        correct_histogram=_to_bool(_cfg(config, "correct_histogram", True)),
        mu_guess=float(_cfg(config, "mu_guess", 0.0)),
        mu_window=float(_cfg(config, "mu_window", 1000.0)),
        sigma_min=float(_cfg(config, "sigma_min", 60.0)),
        sigma_max=float(_cfg(config, "sigma_max", 200.0)),
        c_window=float(_cfg(config, "c_window", 80.0)),
        rewrite=_to_bool(_cfg(config, "rewrite", True)),
        local_dir=env["local_dir"],
        global_dir=env["global_dir"],
    )
