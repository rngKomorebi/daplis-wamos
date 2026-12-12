#!/usr/bin/env python3
"""
Combined Histogram Analysis Worker — lmfit
===========================================
Alternative to ``3_worker_fit_lmfit.py``: instead of fitting every pixel
pair on its own, this sums the delta-t columns named in config.json into a
single histogram and fits that once.

This is the histogram-domain equivalent of
``daplis.functions.fits.fit_with_gaussian_combine``, which pools the raw
delta-t arrays of several pixel pairs into one peak before fitting. Step 1
has already histogrammed the delta-t's by the time we get here, and every
column shares one binning, so summing the columns is the same operation —
``sum_i hist(x_i) == hist(concat(x_i))``.

Which columns to combine comes from ``combine_pairs`` in the
``fit_combined`` section of config.json:

    "combine_pairs": "all"                  every column in the file
    "combine_pairs": ["51_151", "52_152"]   these columns
    "combine_pairs": [[51, 151], [52, 152]] same, as pairs
    "combine_pairs": {"left": "51-53", "right": "151-153"}
                                            the 3x3 cross product

Single job: this is one fit over all selected columns, so only worker 0
does the work and every other worker exits quietly.

Outputs into results/fits/lmfit_combined/:
    combined_corrected.png    — summed histogram
    combined_lmfit.png        — fit plot, annotated with the column count
    combined_fit_summary.pkl  — fit scalars, arrays, and the columns used

The bin-efficiency correction is applied per column *before* summing: the
correction profile is derived from each column's own off-peak windows, so
it describes that pair's TDCs and does not carry over to another pair.
"""
import json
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
import shutil
import sys
from collections.abc import Mapping
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg as _FigureCanvasAgg
from matplotlib.figure import Figure as _Figure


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


def _label_variants(pix1, pix2):
    """Every spelling of a column key the pipeline has ever written."""
    return (f"{pix1}_{pix2}", f"{pix1},{pix2}")


def select_columns(available, combine_pairs):
    """Resolve the ``combine_pairs`` config value to real column keys.

    ``available`` is the key list of the merged dictionary. Returns the
    keys to sum, in config order, plus the entries that matched nothing.
    """
    if combine_pairs is None or (
        isinstance(combine_pairs, str) and combine_pairs.strip().lower() in ("", "all")
    ):
        return list(available), []

    lookup = {k: k for k in available}
    for key in available:
        lookup.setdefault(key.replace("_", ","), key)

    # {"left": "51-53", "right": "151-153"} -> the cross product
    if isinstance(combine_pairs, dict):
        left = _parse_range(combine_pairs.get("left"))
        right = _parse_range(combine_pairs.get("right"))
        wanted = [[a, b] for a in left for b in right]
    else:
        wanted = combine_pairs

    if isinstance(wanted, str):
        wanted = [wanted]

    keys, missing = [], []
    for item in wanted:
        if isinstance(item, (list, tuple)) and len(item) == 2:
            candidates = _label_variants(int(item[0]), int(item[1]))
        else:
            text = str(item).strip()
            parts = text.replace(",", "_").split("_")
            if len(parts) != 2:
                missing.append(item)
                continue
            candidates = _label_variants(parts[0].strip(), parts[1].strip())

        hit = next((lookup[c] for c in candidates if c in lookup), None)
        if hit is None:
            missing.append(item)
        elif hit not in keys:
            keys.append(hit)

    return keys, missing


def _correction_profile(counts, window_masks, win_bins):
    """Per-bin efficiency correction from a column's own off-peak windows."""
    rows = []
    for wmask in window_masks:
        if wmask is None:
            continue
        cut = counts[wmask]
        if cut.size == win_bins and cut.size > 0:
            med = np.median(cut)
            with np.errstate(divide="ignore", invalid="ignore"):
                r = med / cut
                r[~np.isfinite(r)] = 0.0
            rows.append(r)
    if not rows:
        return None
    return np.mean(np.vstack(rows), axis=0)


def _apply_correction(counts, corr, win_bins):
    nblocks = counts.size // win_bins
    if corr is None or nblocks == 0:
        return counts
    head = counts[: nblocks * win_bins].reshape(nblocks, win_bins)
    tail = counts[nblocks * win_bins :]
    return np.concatenate([(head * corr).reshape(-1), tail])


def run_combined_fit(
    npz_path: str,
    combine_pairs,
    range_left: float,
    range_right: float,
    coarse_factor: int,
    fit_range_left: float,
    fit_range_right: float,
    normalize: bool,
    correct_histogram: bool,
    align_peaks: bool,
    mu_guess: float,
    mu_window: float,
    sigma_min: float,
    sigma_max: float,
    c_window: float = 10.0,
    output_tag: str = "combined",
    rewrite: bool = False,
    local_dir: str = None,
    global_dir: str = None,
):
    import lmfit

    npz_path = Path(npz_path)
    data_dir = npz_path.parent

    print("=" * 70)
    print("COMBINED HISTOGRAM ANALYSIS (lmfit)")
    print("=" * 70)
    print(f"NPZ:        {npz_path}")
    print(f"Output:     {data_dir}/results/fits/lmfit_combined/")
    print(f"mu_guess:   {mu_guess} ps  window: ±{mu_window} ps")
    print(f"sigma:      [{sigma_min}, {sigma_max}] ps")
    print(f"contrast:   ±{c_window}% of background")
    print(f"Normalize:  {normalize}  Correction: {correct_histogram}")
    print(f"Align:      {align_peaks}")
    print("=" * 70)

    # ------------------------------------------------------------------ load
    try:
        data = _open_merged(npz_path)
    except Exception as e:
        print(f"CRITICAL ERROR loading merged data: {e}")
        return

    available = list(data.keys())
    if not available:
        print("No data found in file.")
        return

    keys, missing = select_columns(available, combine_pairs)
    if missing:
        print(f"WARNING: {len(missing)} requested column(s) not in the file:")
        for m in missing[:10]:
            print(f"  - {m}")
        if len(missing) > 10:
            print(f"  ... and {len(missing) - 10} more")
    if not keys:
        print("CRITICAL ERROR: none of the requested columns exist in the file.")
        print(f"Available columns start with: {available[:5]}")
        return

    out_dir = data_dir / "results" / "fits" / "lmfit_combined"
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_path = out_dir / f"{output_tag}_fit_summary.pkl"
    if not rewrite and summary_path.exists():
        print(f"Already done ({summary_path.name}) — set rewrite to redo.")
        return

    bins = np.array(data[keys[0]]["bins"], dtype=np.float64)
    bin_centers = 0.5 * (bins[:-1] + bins[1:])
    bw = float(bins[1] - bins[0])

    # Window masks for the bin-efficiency correction — same geometry as step 3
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

    # -------------------------------------------------------------- combine
    combined = np.zeros(bin_centers.size, dtype=np.float64)
    used, skipped_empty, skipped_bins, shifts = [], [], [], {}

    for label in keys:
        entry = data[label]
        col_bins = np.asarray(entry["bins"], dtype=np.float64)
        if col_bins.size != bins.size or not np.allclose(col_bins, bins):
            skipped_bins.append(label)
            continue

        counts = np.asarray(entry["counts"], dtype=np.float64)
        if counts.sum() == 0:
            skipped_empty.append(label)
            continue

        if correct_histogram:
            counts = _apply_correction(
                counts,
                _correction_profile(counts, window_masks, win_bins),
                win_bins,
            )

        # Optional: roll each column so its own peak sits on mu_guess before
        # summing. Off by default — daplis pools the columns as they are, and
        # aligning is only right when the per-pair delays are what you want
        # removed rather than measured.
        if align_peaks:
            search = (bin_centers >= mu_guess - mu_window) & (
                bin_centers <= mu_guess + mu_window
            )
            if search.any():
                peak_x = bin_centers[search][np.argmax(counts[search])]
                shift_bins = int(round((mu_guess - peak_x) / bw))
                if shift_bins:
                    counts = np.roll(counts, shift_bins)
                    if shift_bins > 0:
                        counts[:shift_bins] = 0.0
                    else:
                        counts[shift_bins:] = 0.0
                shifts[label] = shift_bins * bw

        combined += counts
        used.append(label)

    if skipped_bins:
        print(
            f"WARNING: {len(skipped_bins)} column(s) skipped — binning differs "
            f"from {keys[0]}: {skipped_bins[:5]}"
        )
    if skipped_empty:
        print(f"Note: {len(skipped_empty)} empty column(s) skipped.")

    if not used:
        print("CRITICAL ERROR: every selected column was empty or mis-binned.")
        return

    print(f"Combined {len(used)} column(s), {combined.sum():.0f} counts total.")

    # -------------------------------------------------------------- normalize
    counts_raw = combined.copy()
    norm_median = 1.0
    if normalize:
        pos = combined[combined > 0]
        norm_median = np.median(pos) if pos.size > 0 else np.median(combined)
        if norm_median > 0:
            combined = combined / norm_median

    # -------------------------------------------------------------- histogram plot
    if coarse_factor > 1:
        n = (combined.size // coarse_factor) * coarse_factor
        coarse_counts = np.add.reduceat(
            combined[:n], np.arange(0, n, coarse_factor)
        )
        coarse_centers = (
            np.add.reduceat(bin_centers[:n], np.arange(0, n, coarse_factor))
            / coarse_factor
        )
        bar_width = bw * coarse_factor
    else:
        coarse_counts = combined
        coarse_centers = bin_centers
        bar_width = bw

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
    ax.set_title(f"{len(used)} pixel pairs combined", fontsize=30)
    ax.tick_params(labelsize=30)
    ax.set_xlim(range_left, range_right)
    fig.savefig(str(out_dir / f"{output_tag}_corrected.png"))
    fig.clear()
    del fig, ax, coarse_counts, coarse_centers

    # -------------------------------------------------------------- fit prep
    mask_fit = (bin_centers >= fit_range_left) & (bin_centers <= fit_range_right)
    x_fit = bin_centers[mask_fit]
    y_fit = combined[mask_fit]
    raw_fit = counts_raw[mask_fit]

    mask_disp = (bin_centers >= range_left) & (bin_centers <= range_right)
    x_disp = bin_centers[mask_disp]
    y_disp = combined[mask_disp]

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
        print("CRITICAL ERROR: fit range selects no bins.")
        return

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

    # Poisson weights from the summed raw counts, before normalization
    with np.errstate(divide="ignore", invalid="ignore"):
        fit_weights = np.where(
            raw_fit > 0, coarse_factor * norm_median / np.sqrt(raw_fit), 0.0
        )

    # -------------------------------------------------------------- lmfit
    lm_model = lmfit.Model(_gaussian_bckg)
    bckg_est = float(np.median(y_fit))
    _search = (x_fit >= mu_guess - mu_window) & (x_fit <= mu_guess + mu_window)
    mu_init = (
        float(x_fit[_search][np.argmax(y_fit[_search])]) if _search.any() else mu_guess
    )
    c_frac = c_window / 100.0
    c_bound = bckg_est * c_frac
    params = lm_model.make_params(
        C=dict(value=bckg_est * (c_frac * 0.5), min=-c_bound, max=c_bound),
        mu=dict(value=mu_init, min=mu_guess - mu_window, max=mu_guess + mu_window),
        sigma=dict(
            value=0.5 * (sigma_min + sigma_max), min=sigma_min, max=sigma_max
        ),
        bckg=dict(value=bckg_est, min=0.0),
    )

    try:
        result = lm_model.fit(
            y_fit, params, x=x_fit, weights=fit_weights, max_nfev=200
        )
    except Exception as exc:
        print(f"CRITICAL ERROR: could not fit the combined histogram: {exc}")
        return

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

    print(
        f"sigma = ({sig_val:.0f} ± {sig_err:.0f}) ps, "
        f"mu = ({mu_val:.0f} ± {mu_err:.0f}) ps, "
        f"C = ({C_val:.1f} ± {C_err:.1f}) %, SNR = {SNR:.0f}"
    )

    # -------------------------------------------------------------- summary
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
        "combined": {
            "pairs": used,
            "n_pairs": len(used),
            "total_counts": float(counts_raw.sum()),
            "requested": combine_pairs,
            "missing": missing,
            "skipped_empty": skipped_empty,
            "skipped_bins": skipped_bins,
            "align_peaks": align_peaks,
            "shifts_ps": shifts,
        },
        "arrays": {
            "x_fit": x_fit.copy(),
            "residuals": residuals,
            "x_display": x_disp,
            "y_display": y_disp,
            "residuals_display": residuals_disp,
        },
    }
    with open(summary_path, "wb") as f:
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
    ax_fit.set_title(f"{len(used)} pixel pairs combined", fontsize=30)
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
    fig_fit.savefig(str(out_dir / f"{output_tag}_lmfit.png"))
    fig_fit.clear()
    del fig_fit, ax_fit

    # -------------------------------------------------------------- routing
    produced = [
        f"{output_tag}_corrected.png",
        f"{output_tag}_lmfit.png",
        f"{output_tag}_fit_summary.pkl",
    ]
    global_target = None
    if global_dir:
        global_target = Path(global_dir) / "results" / "fits" / "lmfit_combined"
        global_target.mkdir(parents=True, exist_ok=True)
    for fname in produced:
        src = out_dir / fname
        if local_dir:
            Path(local_dir).mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, Path(local_dir) / fname)
        if global_target is not None:
            shutil.copy2(src, global_target / fname)

    print(f"Complete — wrote {', '.join(produced)} into {out_dir}")


# ============================================================================
# MAIN
# ============================================================================


CONFIG_SECTION = "fit_combined"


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
# Everything else comes from config.json in the current working directory.
# Data itself lives under base_dir, not next to the script.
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
    if s is None:
        return []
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

    # Single job: one fit over all selected columns.
    if env["worker_id"] != 0:
        print(f"Worker {env['worker_id']}: combined fit is a single job. Exiting.")
        _sys.exit(0)

    config = _load_config(env["script_dir"])

    merged_path = _os.path.join(
        _histogram_dir(config),
        "merged_histogram_data",
        "histograms_merged_0.npy",
    )

    if not _os.path.exists(merged_path):
        print(f"CRITICAL ERROR: Merged data file not found at {merged_path}")
        print("Ensure step 2 (2_worker_merger.py) has completed successfully.")
        _sys.exit(1)

    run_combined_fit(
        npz_path=merged_path,
        combine_pairs=_cfg(config, "combine_pairs", "all"),
        range_left=float(_cfg(config, "range_left", -20000.0)),
        range_right=float(_cfg(config, "range_right", 20000.0)),
        coarse_factor=int(_cfg(config, "coarse_factor", 1)),
        fit_range_left=float(_cfg(config, "fit_range_left", -3000.0)),
        fit_range_right=float(_cfg(config, "fit_range_right", 3000.0)),
        normalize=_to_bool(_cfg(config, "normalize", False)),
        correct_histogram=_to_bool(_cfg(config, "correct_histogram", True)),
        align_peaks=_to_bool(_cfg(config, "align_peaks", False)),
        mu_guess=float(_cfg(config, "mu_guess", 0.0)),
        mu_window=float(_cfg(config, "mu_window", 1000.0)),
        sigma_min=float(_cfg(config, "sigma_min", 60.0)),
        sigma_max=float(_cfg(config, "sigma_max", 200.0)),
        c_window=float(_cfg(config, "c_window", 80.0)),
        output_tag=str(_cfg(config, "output_tag", "combined")),
        rewrite=_to_bool(_cfg(config, "rewrite", True)),
        local_dir=env["local_dir"],
        global_dir=env["global_dir"],
    )
