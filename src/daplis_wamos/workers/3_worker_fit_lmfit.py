#!/usr/bin/env python3
"""
Step 3: per-pair Gaussian fit of the merged delta-t histograms (lmfit)
=======================================================================
Parallel over pixel pairs: worker <id> of NUM_WORKERS fits its share of the
pairs in step 2's merged histograms (or a final_histograms.npz from the
final merge or step 4).

  - Bounded fit parameters (mu_guess ± mu_window, sigma_min/max)
  - Poisson weights derived from raw counts before normalization
  - Writes per pair into merged_histogram_data/results/fits/lmfit/:
      {pix1}_{pix2}_fit_summary.pkl    — small dict with all fit scalars
                                         and the x_fit/residuals arrays
      {pix1}_{pix2}_corrected.png      — histogram   (save_plots: true)
      {pix1}_{pix2}_lmfit.png          — fit plot    (save_plots: true)

The fit_summary.pkl is intentionally small (no Figure objects); step 5
collects them into one table.

Resume: with rewrite false, a pair whose fit_summary.pkl exists is skipped.
A pair that is refitted, or found empty, loses its old outputs first, so a
stale summary never outlives the data it came from.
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

import pickle
from collections.abc import Mapping
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg as _FigureCanvasAgg
from matplotlib.figure import Figure as _Figure

FITS_SUBDIR = os.path.join("results", "fits", "lmfit")


def _gaussian_bckg(x, C, mu, sigma, bckg):
    return C * np.exp(-((x - mu) ** 2) / (2.0 * sigma**2)) + bckg


def _pair_outputs(out_dir, fig_name):
    return [
        out_dir / f"{fig_name}_fit_summary.pkl",
        out_dir / f"{fig_name}_corrected.png",
        out_dir / f"{fig_name}_lmfit.png",
    ]


def _remove_outputs(paths):
    for path in paths:
        try:
            path.unlink()
        except FileNotFoundError:
            pass


def _stairs_edges(centers, width):
    """Bin edges around equally spaced bin centres."""
    return np.append(centers - width / 2.0, centers[-1] + width / 2.0)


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
    c_window: float = 80.0,
    rewrite: bool = False,
    save_plots: bool = True,
    local_dir: str = None,
    global_dir: str = None,
):
    """Fit this worker's share of the pairs. Raises if the input is unusable."""
    import lmfit

    npz_path = Path(npz_path)
    data_dir = npz_path.parent

    print("=" * 70)
    print(f"HISTOGRAM ANALYSIS WORKER (lmfit) {worker_id}/{num_of_chunks - 1}")
    print("=" * 70)
    print(f"Input:      {npz_path}")
    print(f"Output:     {data_dir / FITS_SUBDIR}")
    print(f"mu_guess:   {mu_guess} ps  window: ±{mu_window} ps")
    print(f"sigma:      [{sigma_min}, {sigma_max}] ps")
    print(f"contrast:   ±{c_window}% of background")
    print(f"Normalize:  {normalize}  Correction: {correct_histogram}")
    print("=" * 70)

    # ------------------------------------------------------------------ load
    data = _open_merged(npz_path)
    pair_labels = list(data.keys())
    if not pair_labels:
        raise ValueError(f"No pairs in {npz_path}")

    # Extract bins from the first pair (they are identical across all pairs)
    bins = np.array(data[pair_labels[0]]["bins"])

    chunks = np.array_split(pair_labels, num_of_chunks)
    my_pairs = chunks[worker_id]

    if len(my_pairs) == 0:
        print(f"Worker {worker_id}: No pairs assigned (Empty Chunk). Exiting safely.")
        return

    # ------------------------------------------------------------------ setup
    out_dir = data_dir / FITS_SUBDIR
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
        outputs = _pair_outputs(out_dir, fig_name)

        # Resume: fit_summary.pkl marks a fully completed pair
        if not rewrite and outputs[0].exists():
            n_skipped += 1
            continue

        # Whatever happens below, no output of an earlier run survives it
        _remove_outputs(outputs)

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
                    head = counts[: nblocks * win_bins].reshape(nblocks, win_bins)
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

        # -------------------------------------------------------------- histogram plot
        if save_plots:
            if coarse_factor > 1:
                n = (counts.size // coarse_factor) * coarse_factor
                coarse_counts = np.add.reduceat(
                    counts[:n], np.arange(0, n, coarse_factor)
                )
                coarse_centers = (
                    np.add.reduceat(shifted_centers[:n], np.arange(0, n, coarse_factor))
                    / coarse_factor
                )
                bar_width = bw * coarse_factor
            else:
                coarse_counts = counts
                coarse_centers = shifted_centers
                bar_width = bw

            fig = _Figure(figsize=(16, 10))
            fig.subplots_adjust(top=0.94, right=0.93)
            _FigureCanvasAgg(fig)
            ax = fig.add_subplot(111)
            # One path instead of ~2,800 bar patches: same picture, a third
            # of the time per pair.
            ax.stairs(
                coarse_counts,
                _stairs_edges(coarse_centers, bar_width),
                fill=True,
                color="teal",
            )
            ax.set_xlabel(r"$\Delta t$ (ps)", fontsize=30)
            ax.set_ylabel("Counts (-)", fontsize=30)
            ax.set_title(f"Pixels {pix1},{pix2}", fontsize=30)
            ax.tick_params(labelsize=30)
            ax.set_xlim(range_left, range_right)
            fig.savefig(str(outputs[1]))
            fig.clear()
            del fig, ax, coarse_counts, coarse_centers

        # -------------------------------------------------------------- fit prep
        mask_fit = (shifted_centers >= fit_range_left) & (
            shifted_centers <= fit_range_right
        )
        x_fit = shifted_centers[mask_fit]
        y_fit = counts[mask_fit]
        raw_fit = counts_raw[mask_fit]

        # Display-window slice — coarse-factored to match the fit plot
        mask_disp = (shifted_centers >= range_left) & (shifted_centers <= range_right)
        x_disp = shifted_centers[mask_disp]
        y_disp = counts[mask_disp]
        del counts, counts_raw, shifted_centers

        if coarse_factor > 1:
            nd = (y_disp.size // coarse_factor) * coarse_factor
            y_disp = (
                np.add.reduceat(y_disp[:nd], np.arange(0, nd, coarse_factor))
                / coarse_factor
            )
            x_disp = (
                np.add.reduceat(x_disp[:nd], np.arange(0, nd, coarse_factor))
                / coarse_factor
            )

        if x_fit.size == 0 or y_fit.size == 0:
            n_done += 1
            continue

        if coarse_factor > 1:
            m = (y_fit.size // coarse_factor) * coarse_factor
            x_fit = x_fit[:m]
            y_fit = y_fit[:m]
            raw_fit = raw_fit[:m]
            y_fit = (
                np.add.reduceat(y_fit, np.arange(0, m, coarse_factor)) / coarse_factor
            )
            raw_fit = np.add.reduceat(raw_fit, np.arange(0, m, coarse_factor))
            x_fit = (
                np.add.reduceat(x_fit, np.arange(0, m, coarse_factor)) / coarse_factor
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
        with open(outputs[0], "wb") as f:
            pickle.dump(summary, f)

        # -------------------------------------------------------------- fit plot
        if save_plots:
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
            fig_fit.savefig(str(outputs[2]))
            fig_fit.clear()
            del fig_fit, ax_fit

        # ------------------------------------------------------------- platform routing
        _route_outputs(outputs, local_dir, global_dir, FITS_SUBDIR)

        del result, x_fit, y_fit, fit_weights, residuals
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
    """The '<left>x<right>' folder step 1 writes for the configured pixels."""
    return _pixels_tag(
        _parse_range(_cfg(config, "pixels_left")),
        _parse_range(_cfg(config, "pixels_right")),
    )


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
# MERGED HISTOGRAM READER
# ============================================================================
# Shared by step 3 and fit_combined; the two copies must stay identical
# (tests/test_handshake.py checks them).
# ============================================================================


class _MergedRows(Mapping):
    """Read-only {label: {"counts", "bins"}} over a 2-D counts array."""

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


def _find_merged(histogram_dir):
    """The merged histograms of a pixel folder, or None.

    Step 2's histograms_merged_0.npy when it exists, else the
    final_histograms.npz written by the final merge or by step 4.
    """
    merged_dir = _os.path.join(histogram_dir, "merged_histogram_data")
    for name in ("histograms_merged_0.npy", "final_histograms.npz"):
        path = _os.path.join(merged_dir, name)
        if _os.path.isfile(path):
            return path
    return None


def _open_merged(path):
    """Merged histograms as {label: {"counts", "bins"}}.

    ``path`` is step 2's dict (histograms_merged_0.npy) or a
    final_histograms.npz. For the dict, the memory-mapped side files
    (<stem>.counts.npy + <stem>.index.npz) are used when the index names
    exactly that counts file and is at least as new as the dict, so a
    worker reads only the rows it touches; otherwise the whole dict is
    unpickled.
    """
    path = Path(path)
    if path.suffix == ".npz":
        with np.load(str(path)) as data:
            labels = [str(x) for x in data["pair_labels"]]
            return _MergedRows(data["counts"], labels, np.asarray(data["bins"]))
    stem = str(path.with_suffix(""))
    counts_path = Path(stem + ".counts.npy")
    index_path = Path(stem + ".index.npz")
    if counts_path.exists() and index_path.exists():
        st = counts_path.stat()
        with np.load(str(index_path)) as index:
            matches = (
                "counts_size" in index
                and int(index["counts_size"]) == st.st_size
                and int(index["counts_mtime_ns"]) == st.st_mtime_ns
                and index_path.stat().st_mtime >= path.stat().st_mtime
            )
            if matches:
                labels = [str(x) for x in index["pair_labels"]]
                bins = np.asarray(index["bins"])
        if matches:
            counts = np.load(str(counts_path), mmap_mode="r")
            if counts.shape[0] == len(labels):
                return _MergedRows(counts, labels, bins)
    return np.load(str(path), allow_pickle=True).item()


# END OF MERGED HISTOGRAM READER


if __name__ == "__main__":
    env = _platform_env()
    config = _load_config(env["script_dir"])

    # Step 2's histograms_merged_0.npy, else a final_histograms.npz
    merged_path = _find_merged(_histogram_dir(config))
    if merged_path is None:
        print(
            "CRITICAL ERROR: no merged histograms in "
            f"{_os.path.join(_histogram_dir(config), 'merged_histogram_data')}"
        )
        print("Run step 2 (2_worker_merger.py) or the final merge first.")
        _sys.exit(1)

    try:
        run_analysis(
            npz_path=merged_path,
            worker_id=env["worker_id"],
            num_of_chunks=env["num_of_chunks"],
            range_left=float(_cfg(config, "range_left", -20000.0)),
            range_right=float(_cfg(config, "range_right", 20000.0)),
            coarse_factor=int(_cfg(config, "coarse_factor", 1)),
            fit_range_left=float(_cfg(config, "fit_range_left", -10000.0)),
            fit_range_right=float(_cfg(config, "fit_range_right", 5000.0)),
            normalize=_to_bool(_cfg(config, "normalize", False)),
            correct_histogram=_to_bool(_cfg(config, "correct_histogram", True)),
            mu_guess=float(_cfg(config, "mu_guess", 0.0)),
            mu_window=float(_cfg(config, "mu_window", 1000.0)),
            sigma_min=float(_cfg(config, "sigma_min", 60.0)),
            sigma_max=float(_cfg(config, "sigma_max", 200.0)),
            c_window=float(_cfg(config, "c_window", 80.0)),
            rewrite=_to_bool(_cfg(config, "rewrite", True)),
            save_plots=_to_bool(_cfg(config, "save_plots", True)),
            local_dir=env["local_dir"],
            global_dir=env["global_dir"],
        )
    except Exception as exc:
        print(f"CRITICAL ERROR: {exc}")
        _sys.exit(1)
