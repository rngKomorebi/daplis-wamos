"""Step 3 and fit_combined on histograms with a known peak.

The synthetic histograms carry what real ones do: a flat background times a
pattern that repeats every 2.5 ns (the TDC's uneven fine bins), a Gaussian
peak of known contrast, and Poisson noise. The fit must return the contrast
it was given, whatever the counts per bin, the peak position or the build
range.
"""

import pickle

import numpy as np
import pytest

from .conftest import load_worker

BW = 2500 / 140


@pytest.fixture(scope="module")
def step3():
    return load_worker("3_worker_fit_lmfit.py")


@pytest.fixture(scope="module")
def combined():
    return load_worker("_3_worker_fit_combined.py")


def _bins(left=-20000.0, right=20000.0):
    return np.append(np.arange(left, right, BW), right)


def _pattern(bins, depth=0.15, seed=0):
    """Efficiency of every bin: a fixed random comb repeating every 2.5 ns."""
    comb = 1 + depth * np.random.default_rng(seed).uniform(-1, 1, 140)
    comb /= comb.mean()
    phase = np.round((bins[:-1] + 20000.0) / BW).astype(int) % 140
    return comb[phase]


def _expected(bins, per_bin, contrast, mu=-300.0, sigma=120.0, seed=0, comb=True):
    """Return the expected counts: background x comb x (1 + Gaussian peak)."""
    x = 0.5 * (bins[:-1] + bins[1:])
    shape = 1 + contrast * np.exp(-((x - mu) ** 2) / (2 * sigma**2))
    return per_bin * shape * (_pattern(bins, seed=seed) if comb else 1.0)


def _histogram(rng, bins, per_bin, contrast, mu=-300.0, sigma=120.0, seed=0):
    lam = _expected(bins, per_bin, contrast, mu, sigma, seed)
    return rng.poisson(lam).astype(np.int64)


def _merged(tmp_path, columns, bins):
    """Write a step-2 dict into tmp_path/merged_histogram_data; return its path."""
    out = tmp_path / "merged_histogram_data"
    out.mkdir(parents=True, exist_ok=True)
    path = out / "histograms_merged_0.npy"
    np.save(path, {k: {"counts": c, "bins": bins} for k, c in columns.items()})
    return path


FIT = dict(
    range_left=-20000.0,
    range_right=20000.0,
    coarse_factor=1,
    fit_range_left=-3000.0,
    fit_range_right=3000.0,
    mu_guess=0.0,
    mu_window=1000.0,
    sigma_min=60.0,
    sigma_max=200.0,
    c_window=80.0,
    save_plots=False,
)


def _fit_pairs(step3, path, **kw):
    args = dict(FIT, normalize=False, correct_histogram=True, rewrite=True)
    args.update(kw)
    step3.run_analysis(str(path), 0, 1, **args)
    fits = path.parent / "results" / "fits" / "lmfit"
    out = {}
    for f in fits.glob("*_fit_summary.pkl"):
        with open(f, "rb") as fh:
            out[f.name[: -len("_fit_summary.pkl")]] = pickle.load(fh)
    return out


@pytest.mark.parametrize("left, right", [(-20000.0, 20000.0), (-21000.0, 21000.0)])
@pytest.mark.parametrize("true_c", [3.0, 60.0])
def test_noise_free_peak_is_recovered_exactly(step3, tmp_path, left, right, true_c):
    # Noise-free counts: any leak of the peak into the correction profile
    # (the peak at -300 ps sits next to the window edge at 0) or a profile
    # applied out of phase (a build range off the 2.5 ns grid) shows up as
    # a wrong contrast. Before the fix: 3.00 -> 2.91, 60 -> 58.3, and with
    # +-21 ns chi2_red 98.
    bins = _bins(left, right)
    columns = {"0_1": _expected(bins, 1000.0, true_c / 100.0)}
    fit = _fit_pairs(step3, _merged(tmp_path, columns, bins))["0_1"]["params"]
    assert fit["C"] == pytest.approx(true_c, abs=0.01)
    assert fit["mu"] == pytest.approx(-300.0, abs=0.5)
    assert fit["sigma"] == pytest.approx(120.0, abs=0.5)


def test_known_contrast_with_noise(step3, tmp_path):
    rng = np.random.default_rng(1)
    bins = _bins()
    columns = {f"0_{k}": _histogram(rng, bins, 200.0, 0.20) for k in range(1, 9)}
    fits = _fit_pairs(step3, _merged(tmp_path, columns, bins))
    c = np.array([f["params"]["C"] for f in fits.values()])
    err = np.array([f["params"]["C_err"] for f in fits.values()])
    assert all(f["correction"].startswith("profile from") for f in fits.values())
    assert abs(c.mean() - 20.0) < 3 * np.nanmean(err) / np.sqrt(c.size)


def test_correction_removes_the_comb(step3, tmp_path):
    rng = np.random.default_rng(2)
    bins = _bins()
    columns = {"0_1": _histogram(rng, bins, 400.0, 0.0)}
    path = _merged(tmp_path, columns, bins)
    on = _fit_pairs(step3, path)["0_1"]["params"]["chi2red"]
    off = _fit_pairs(step3, path, correct_histogram=False)["0_1"]["params"]["chi2red"]
    assert off > 2.0  # the comb is far above Poisson noise at 400 per bin
    assert on < 1.3


@pytest.mark.parametrize("per_bin", [0.3, 1.0, 3.0])
def test_low_counts_keep_their_total(step3, per_bin):
    bins = _bins()
    counts = np.random.default_rng(4).poisson(per_bin, bins.size - 1).astype(float)
    exclude = step3._peak_region(0.0, 1000.0, 200.0)
    profile, phase, note = step3._correction_profile(counts, bins, exclude)
    corrected = step3._apply_correction(counts, profile, phase)
    if profile is None:
        assert "correction skipped" in note
        np.testing.assert_array_equal(corrected, counts)
    else:
        assert abs(corrected.sum() / counts.sum() - 1) < 0.05


def test_low_counts_do_not_pull_the_background_down(step3, tmp_path):
    # Weights from the observed counts put the background at 0.78 of the
    # truth at 5 counts per bin; weights from the model do not.
    rng = np.random.default_rng(5)
    bins = _bins()
    columns = {
        f"0_{k}": rng.poisson(_expected(bins, 5.0, 0.20, comb=False))
        for k in range(1, 41)
    }
    fits = _fit_pairs(step3, _merged(tmp_path, columns, bins), correct_histogram=False)
    bckg = np.array([f["params"]["bckg"] for f in fits.values()])
    assert abs(bckg.mean() / 5.0 - 1) < 0.015


def test_every_pair_gets_a_summary(step3, tmp_path):
    rng = np.random.default_rng(6)
    bins = _bins()
    columns = {
        "0_1": _histogram(rng, bins, 50.0, 0.1),
        "0_2": rng.poisson(0.3, bins.size - 1).astype(np.int64),  # sparse
        "0_3": np.where(np.arange(bins.size - 1) < 5, 1, 0).astype(np.int64),
    }
    fits = _fit_pairs(step3, _merged(tmp_path, columns, bins))
    assert sorted(fits) == ["0_1", "0_2", "0_3"]
    assert fits["0_1"]["status"] == "ok"
    assert fits["0_2"]["status"] == "ok"  # median 0, still fitted
    assert fits["0_3"]["status"] == "fit_failed"  # nothing in the fit range
    assert np.isnan(fits["0_3"]["params"]["C"])
    for key in ("success", "nfev", "C_at_bound", "mu_at_bound", "sigma_at_bound"):
        assert key in fits["0_1"]["params"]


def test_snr_does_not_depend_on_normalize(step3, tmp_path):
    rng = np.random.default_rng(7)
    bins = _bins()
    path = _merged(tmp_path, {"0_1": _histogram(rng, bins, 100.0, 0.1)}, bins)
    plain = _fit_pairs(step3, path)["0_1"]["params"]
    normed = _fit_pairs(step3, path, normalize=True)["0_1"]["params"]
    assert normed["SNR"] == pytest.approx(plain["SNR"], rel=1e-3)
    assert normed["C"] == pytest.approx(plain["C"], rel=1e-3)


def _fit_combined(combined, path, **kw):
    args = dict(
        FIT,
        combine_pairs="all",
        normalize=False,
        correct_histogram=True,
        align_peaks=False,
        rewrite=True,
    )
    args.update(kw)
    summary = combined.run_combined_fit(str(path), **args)
    with open(summary, "rb") as fh:
        return pickle.load(fh)


def test_low_count_columns_combine_to_the_true_contrast(combined, tmp_path):
    rng = np.random.default_rng(8)
    bins = _bins()
    # 100 pairs at 2 counts per bin, each with its own comb
    columns = {
        f"0_{k}": rng.poisson(_expected(bins, 2.0, 0.20, mu=0.0, seed=k))
        for k in range(1, 101)
    }
    raw_total = sum(c.sum() for c in columns.values())
    out = _fit_combined(combined, _merged(tmp_path, columns, bins))
    # Correcting each column first erased most of these counts
    assert abs(out["params"]["C"] - 20.0) < 3 * out["params"]["C_err"]
    assert out["params"]["C_err"] < 3.0
    assert out["combined"]["total_counts"] == raw_total


def test_align_peaks_does_not_make_a_peak_from_noise(combined, tmp_path):
    rng = np.random.default_rng(9)
    bins = _bins()
    columns = {
        f"0_{k}": rng.poisson(30.0 * _pattern(bins, seed=k)).astype(np.int64)
        for k in range(1, 61)
    }
    out = _fit_combined(combined, _merged(tmp_path, columns, bins), align_peaks=True)
    assert len(out["combined"]["not_aligned"]) == 60
    assert abs(out["params"]["C"]) < 3.0
