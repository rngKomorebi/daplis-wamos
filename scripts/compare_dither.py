"""Dither vs the bin-efficiency correction on one pixel selection."""

import importlib.util

import komorebi_mpl as kmpl
import lmfit
import numpy as np
from matplotlib import pyplot as plt

from daplis_wamos import workers_dir

kmpl.use("sci_pure")

# The same pixel selection built twice by step 1 and merged: once with
# "dither": false (folder <pixels>) and once with "dither": true
# (<pixels>_dither), both in common
hist_root = r"/home/kulkoser/2025.08.27,28,29-09.01/histogram_data"
pixels = "0-26x0-255"

# Fit settings as in step3_fit_lmfit
fit_range = (-10000.0, 5000.0)
mu_guess, mu_window = 0.0, 1000.0
sigma_min, sigma_max = 60.0, 200.0
c_window = 80.0
n_pairs = 200  # the pairs with the most counts


# Step 3's own correction and fit, so the comparison uses exactly that code
spec = importlib.util.spec_from_file_location(
    "step3", workers_dir() / "3_worker_fit_lmfit.py"
)
step3 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(step3)

plain = step3._open_merged(step3._find_merged(f"{hist_root}/{pixels}"))
dither = step3._open_merged(step3._find_merged(f"{hist_root}/{pixels}_dither"))
labels = [k for k in plain if k in dither]
totals = np.array([plain[k]["counts"].sum() for k in labels])
labels = [labels[i] for i in np.argsort(totals)[::-1][:n_pairs]]
bins = np.asarray(plain[labels[0]]["bins"], dtype=float)
centers = 0.5 * (bins[:-1] + bins[1:])
exclude = step3._peak_region(mu_guess, mu_window, sigma_max)


def comb_chi2(counts):
    """chi2/dof of the off-peak counts folded on 2.5 ns, against flat."""
    off = (centers < exclude[0]) | (centers > exclude[1])
    phase = np.round((bins[:-1] + 20000.0) / (2500 / 140)).astype(int) % 140
    folded = np.bincount(phase[off], weights=counts[off], minlength=140)
    return np.sum((folded - folded.mean()) ** 2 / folded.mean()) / 139


model = lmfit.Model(step3._gaussian_bckg)


def fit(counts, correct):
    """Fitted parameters of one histogram, as step 3 computes them."""
    counts = counts.astype(float)
    if correct:
        profile, phase, _ = step3._correction_profile(counts, bins, exclude)
        counts = step3._apply_correction(counts, profile, phase)
    m = (centers >= fit_range[0]) & (centers <= fit_range[1])
    result = step3._fit_peak(
        model,
        centers[m],
        counts[m],
        1.0,
        mu_guess,
        mu_window,
        (sigma_min, sigma_max),
        c_window,
    )
    return step3._fit_summary_params(result, 1.0)


# A: plain, no correction; B: plain + correction; C: dither; D: dither + correction
variants = {
    "A": (plain, False),
    "B": (plain, True),
    "C": (dither, False),
    "D": (dither, True),
}
params = {v: [] for v in variants}
for label in labels:
    for v, (data, correct) in variants.items():
        params[v].append(fit(data[label]["counts"], correct))
params = {
    v: {k: np.array([p[k] for p in rows]) for k in rows[0]}
    for v, rows in params.items()
}
comb = {
    "plain": np.array([comb_chi2(plain[k]["counts"]) for k in labels]),
    "dither": np.array([comb_chi2(dither[k]["counts"]) for k in labels]),
}

for v in variants:
    p = params[v]
    print(
        f"{v}: chi2_red {np.median(p['chi2red']):.2f}, C {np.median(p['C']):.2f} %, "
        f"sigma {np.median(p['sigma']):.0f} ps, sigma at bound {p['sigma_at_bound'].mean():.0%}"
    )
print(
    f"comb chi2/dof, median: plain {np.median(comb['plain']):.2f}, dither {np.median(comb['dither']):.2f}"
)


# How much 2.5 ns comb is left: about 1 is Poisson noise only
plt.figure()
edges = np.logspace(-0.5, np.log10(max(comb["plain"].max(), 10)), 40)
plt.hist(comb["plain"], bins=edges, histtype="step", label="Plain")
plt.hist(comb["dither"], bins=edges, histtype="step", label="Dither")
plt.xscale("log")
plt.xlabel(r"Comb $\chi^2$/dof, off-peak, folded on 2.5 ns (-)")
plt.ylabel("Pairs (-)")
plt.legend(loc="upper right")


# Fit quality per variant
plt.figure()
for v in variants:
    plt.hist(params[v]["chi2red"], bins=40, histtype="step", label=v)
plt.xlabel(r"$\chi^2_\mathrm{red}$ of the fit (-)")
plt.ylabel("Pairs (-)")
plt.legend(loc="upper right")


# Contrast: each variant against B (today's default)
plt.figure()
for v in ("A", "C", "D"):
    plt.plot(params["B"]["C"], params[v]["C"], "o", markersize=3, label=v)
lim = np.nanpercentile(params["B"]["C"], [1, 99])
plt.plot(lim, lim, color="black", linewidth=0.8)
plt.xlabel("C, plain + correction (%)")
plt.ylabel("C, other variant (%)")
plt.legend(loc="upper left")
