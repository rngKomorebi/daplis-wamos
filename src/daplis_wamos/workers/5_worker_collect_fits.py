#!/usr/bin/env python3
"""
Fit Summary Collector
=====================
Gathers every per-pair ``{pix1}_{pix2}_fit_summary.pkl`` written by step 3
(3_worker_fit_lmfit.py) into one pickle and plots the fit parameters.

Outputs, in ``results/fits/lmfit_collected/``:

  <output_tag>.pkl               — {"params": {column: 1-D array}, "meta": {...}}
                                   one row per pair; pd.DataFrame(d["params"])
                                   turns it into a table
  <output_tag>_map_<param>.png   — pixel map: x = pix2, y = pix1, colour = param
  <output_tag>_hist2d_<a>_<b>.png — 2-D histogram of param a vs param b

Only the scalar fit parameters are kept (C, mu, sigma, bckg, their errors,
chi2red, nfree, SNR); the per-pair arrays (x_fit, residuals, display data)
stay in the step-3 files. Errors lmfit could not estimate (None) become NaN.

scope "all" collects from every <pixel range> folder under histogram_data/
(the five pixel_chunking runs together cover the full sensor); "current"
reads only the folder named by pixels_left/pixels_right. If a pair turns up
in more than one folder, the newest file wins.

Single job: workers other than 0 exit immediately.
"""

import os
import pickle
import re
from glob import glob

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg as _FigureCanvasAgg
from matplotlib.colors import LogNorm as _LogNorm
from matplotlib.figure import Figure as _Figure

_SUMMARY_RE = re.compile(r"^(\d+)_(\d+)_fit_summary\.pkl$")

_UNITS = {
    "mu": "ps",
    "mu_err": "ps",
    "sigma": "ps",
    "sigma_err": "ps",
    "C": "%",
    "C_err": "%",
    "SNR": "σ",
}


def _label(param):
    unit = _UNITS.get(param)
    return f"{param} ({unit})" if unit else param


def _to_float(v):
    try:
        return np.nan if v is None else float(v)
    except (TypeError, ValueError):
        return np.nan


def find_summaries(fit_dirs):
    """{(pix1, pix2): (path, folder)} over all fit dirs; newest file wins."""
    found = {}
    n_dupes = 0
    for fit_dir, folder in fit_dirs:
        for path in glob(os.path.join(fit_dir, "*_fit_summary.pkl")):
            m = _SUMMARY_RE.match(os.path.basename(path))
            if not m:
                continue
            key = (int(m.group(1)), int(m.group(2)))
            if key in found:
                n_dupes += 1
                if os.path.getmtime(path) <= os.path.getmtime(found[key][0]):
                    continue
            found[key] = (path, folder)
    return found, n_dupes


def collect(found):
    """Read every summary pickle into column arrays, sorted by (pix1, pix2)."""
    keys = sorted(found)
    rows = []
    columns = []
    n_failed = 0
    for i, key in enumerate(keys):
        if i % 2000 == 0:
            print(f"  reading {i + 1}/{len(keys)}")
        path, folder = found[key]
        try:
            with open(path, "rb") as fh:
                params = pickle.load(fh)["params"]
        except Exception as e:
            print(f"  Warning - failed to read {path}: {e}")
            n_failed += 1
            continue
        for name in params:
            if name not in columns:
                columns.append(name)
        rows.append((key, folder, params))

    out = {
        "pix1": np.array([r[0][0] for r in rows], dtype=np.int32),
        "pix2": np.array([r[0][1] for r in rows], dtype=np.int32),
        "folder": np.array([r[1] for r in rows], dtype=str),
    }
    for name in columns:
        out[name] = np.array(
            [_to_float(r[2].get(name)) for r in rows], dtype=np.float64
        )
    return out, n_failed


def _color_limits(values, percentiles):
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return None, None
    lo, hi = np.percentile(finite, percentiles)
    return (lo, hi) if hi > lo else (None, None)


def plot_map(cols, param, out_path, percentiles, cmap):
    """Pixel-pair map: rows = pix1, columns = pix2, colour = param."""
    pix1, pix2, vals = cols["pix1"], cols["pix2"], cols[param]
    lo = int(min(pix1.min(), pix2.min()))
    hi = int(max(pix1.max(), pix2.max()))
    grid = np.full((hi - lo + 1, hi - lo + 1), np.nan)
    grid[pix1 - lo, pix2 - lo] = vals

    vmin, vmax = _color_limits(vals, percentiles)

    fig = _Figure(figsize=(14, 12))
    _FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)
    im = ax.imshow(
        grid,
        origin="lower",
        extent=[lo - 0.5, hi + 0.5, lo - 0.5, hi + 0.5],
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        interpolation="nearest",
    )
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label(_label(param), fontsize=24)
    cbar.ax.tick_params(labelsize=20)
    ax.set_xlabel("Pixel 2 (-)", fontsize=24)
    ax.set_ylabel("Pixel 1 (-)", fontsize=24)
    ax.set_title(
        f"{param}: {np.isfinite(vals).sum()} pairs", fontsize=24
    )
    ax.tick_params(labelsize=20)
    fig.savefig(out_path)
    fig.clear()


def plot_hist2d(cols, p_x, p_y, out_path, bins, log_scale, percentiles):
    """2-D histogram of one fit parameter against another."""
    x, y = cols[p_x], cols[p_y]
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if x.size == 0:
        print(f"  Skipped {p_x} vs {p_y}: no finite values")
        return False

    # Axis span from the same percentiles as the maps, so a handful of
    # runaway fits does not squeeze everything into one bin.
    x_lo, x_hi = _color_limits(x, percentiles)
    y_lo, y_hi = _color_limits(y, percentiles)
    span = None
    if x_lo is not None and y_lo is not None:
        span = [[x_lo, x_hi], [y_lo, y_hi]]

    fig = _Figure(figsize=(14, 12))
    _FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)
    _, _, _, im = ax.hist2d(
        x,
        y,
        bins=bins,
        range=span,
        cmin=1,
        norm=_LogNorm() if log_scale else None,
        cmap="viridis",
    )
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("# of pairs (-)", fontsize=24)
    cbar.ax.tick_params(labelsize=20)
    ax.set_xlabel(_label(p_x), fontsize=24)
    ax.set_ylabel(_label(p_y), fontsize=24)
    ax.set_title(f"{p_y} vs {p_x}: {x.size} pairs", fontsize=24)
    ax.tick_params(labelsize=20)
    fig.savefig(out_path)
    fig.clear()
    return True


def run_collect(
    fit_dirs,
    out_dir,
    output_tag="fit_summary_all",
    maps=("sigma", "mu", "C", "SNR"),
    hist2d=(("mu", "sigma"),),
    hist2d_bins=100,
    hist2d_log=False,
    color_percentiles=(1, 99),
    cmaps=None,
):
    """Collect step-3 summaries into one pickle and plot them.

    Returns the list of written files.
    """
    cmaps = cmaps or {}
    print(f"Searching {len(fit_dirs)} fit folder(s):")
    for d, _ in fit_dirs:
        print(f"  {d}")

    found, n_dupes = find_summaries(fit_dirs)
    if not found:
        raise FileNotFoundError(
            "No *_fit_summary.pkl files found. Run step 3 first."
        )
    print(f"Found {len(found)} pairs ({n_dupes} duplicates resolved by mtime)")

    cols, n_failed = collect(found)
    n_pairs = cols["pix1"].size
    if n_pairs == 0:
        raise ValueError("Every summary file failed to load.")

    os.makedirs(out_dir, exist_ok=True)
    written = []

    pkl_path = os.path.join(out_dir, f"{output_tag}.pkl")
    with open(pkl_path, "wb") as fh:
        pickle.dump(
            {
                "params": cols,
                "meta": {
                    "n_pairs": n_pairs,
                    "n_failed": n_failed,
                    "n_duplicates": n_dupes,
                    "source_dirs": [d for d, _ in fit_dirs],
                },
            },
            fh,
        )
    written.append(pkl_path)
    print(f"✓ Saved {n_pairs} pairs to {pkl_path}")

    params = [c for c in cols if c not in ("pix1", "pix2", "folder")]

    for p in maps:
        if p not in params:
            print(f"  Skipped map '{p}': not a fit parameter ({params})")
            continue
        path = os.path.join(out_dir, f"{output_tag}_map_{p}.png")
        plot_map(cols, p, path, color_percentiles, cmaps.get(p, "viridis"))
        written.append(path)
        print(f"✓ Map {path}")

    for pair in hist2d:
        p_x, p_y = pair
        if p_x not in params or p_y not in params:
            print(f"  Skipped hist2d {p_x} vs {p_y}: unknown parameter")
            continue
        path = os.path.join(out_dir, f"{output_tag}_hist2d_{p_x}_{p_y}.png")
        if plot_hist2d(
            cols, p_x, p_y, path, hist2d_bins, hist2d_log, color_percentiles
        ):
            written.append(path)
            print(f"✓ 2-D histogram {path}")

    print(
        f"Complete — pairs={n_pairs}, failed={n_failed}, "
        f"duplicates={n_dupes}"
    )
    return written


CONFIG_SECTION = "step5_collect_fits"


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


def _histogram_root(config):
    """<base_dir>/<data_folder>/histogram_data."""
    data_folder = _cfg(config, "data_folder") or _cfg(config, "data_path")
    if not data_folder:
        raise KeyError("config.json must contain 'data_folder' or 'data_path'")
    return _os.path.join(_data_root(config), data_folder, "histogram_data")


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
    # Single job: every extra worker would redo the same collection and
    # race to write the same output files.
    if env["worker_id"] != 0:
        print(f"Worker {env['worker_id']}: fit collection is a single job. Exiting.")
        _sys.exit(0)
    config = _load_config(env["script_dir"])

    hist_root = _histogram_root(config)
    # Step 3 writes next to the merged histogram it reads:
    # <pix>/merged_histogram_data/results/fits/lmfit
    fits_subdir = _os.path.join(
        "merged_histogram_data", "results", "fits", "lmfit"
    )
    scope = str(_cfg(config, "scope", "all")).strip().lower()

    if scope == "all":
        # Every <pixel range> folder that step 3 has run in.
        fit_dirs = sorted(
            (d, _Path(d).parents[3].name)  # <pix>/merged_histogram_data/results/fits/lmfit
            for d in glob(_os.path.join(hist_root, "*", fits_subdir))
            if _os.path.isdir(d)
        )
        out_dir = _os.path.join(hist_root, "results", "fits", "lmfit_collected")
    elif scope == "current":
        pix_dir = _pixel_dirname(config)
        fit_dirs = [(_os.path.join(hist_root, pix_dir, fits_subdir), pix_dir)]
        out_dir = _os.path.join(
            hist_root, pix_dir, "results", "fits", "lmfit_collected"
        )
    else:
        print(f"CRITICAL ERROR: scope must be 'all' or 'current', got '{scope}'")
        _sys.exit(1)

    print("=" * 70)
    print("DAPLIS: FIT SUMMARY COLLECTOR")
    print("=" * 70)
    print(f"Histogram root: {hist_root}")
    print(f"Scope:          {scope}")
    print(f"Output:         {out_dir}")
    print("=" * 70)

    if not fit_dirs:
        print(f"CRITICAL ERROR: no */{fits_subdir} folders under {hist_root}")
        print("Ensure step 3 (3_worker_fit_lmfit.py) has completed.")
        _sys.exit(1)

    try:
        written = run_collect(
            fit_dirs,
            out_dir,
            output_tag=str(_cfg(config, "output_tag", "fit_summary_all")),
            maps=list(_cfg(config, "maps", ["sigma", "mu", "C", "SNR"])),
            hist2d=[tuple(p) for p in _cfg(config, "hist2d", [["mu", "sigma"]])],
            hist2d_bins=int(_cfg(config, "hist2d_bins", 100)),
            hist2d_log=_to_bool(_cfg(config, "hist2d_log", False)),
            color_percentiles=tuple(_cfg(config, "color_percentiles", [1, 99])),
            cmaps=dict(_cfg(config, "cmaps", {"mu": "RdBu_r"})),
        )
    except (FileNotFoundError, ValueError) as e:
        print(f"CRITICAL ERROR: {e}")
        _sys.exit(1)

    _route_outputs(
        written,
        env["local_dir"],
        env["global_dir"],
        "lmfit_collected",
    )
