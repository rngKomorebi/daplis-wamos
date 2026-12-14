"""Dither in step 1: random photons give a flat delta-t histogram.

A TDC puts a photon into fine code k when it arrives inside that code's
interval [cal[k-1], cal[k]) of the 2.5 ns period; the intervals are unequal.
These tests make codes that way from photons with uniform true times, using
daplis' bundled calibration, and push them through step 1's calibration and
binning. Without dither every photon of a code sits on one calibrated time,
and binning those discrete times on the uniform 17.86 ps grid gives a comb
that repeats every 2.5 ns; with dither the comb is gone.
"""

import json

import numpy as np
import pytest

from .conftest import DB, FW, MB, daplis_params_dir, load_worker, write_dat

BW = 2500 / 140
PAIR = (5, 30)


@pytest.fixture(scope="module")
def step1():
    return load_worker("1_worker_histogram_builder.py")


@pytest.fixture(scope="module")
def worker(step1):
    w = step1.DirectHistogramWorker()
    w.load_calibration_once(str(daplis_params_dir() / "calibration_data"), DB, MB, FW)
    return w


def _codes(worker, pixel, times):
    """TDC codes of photons arriving at `times` (ps), as the TDC bins them."""
    edges = worker.calibration_matrix[pixel]  # right edge of every code
    coarse, within = np.divmod(times, 2500.0)
    fine = np.minimum(np.searchsorted(edges, within, side="right"), 139)
    return coarse.astype(np.int64) * 140 + fine


def _histogram(step1, worker, rng, dither, cycles=400, hits=400, length=8e6):
    """Delta-t histogram of PAIR from uniform, uncorrelated photons."""
    bins = np.append(np.arange(-20000.0, 20000.0, BW), 20000.0)
    hist = np.zeros(bins.size - 1, dtype=np.int32)
    for c in range(cycles):
        stamps = []
        for pixel in PAIR:
            codes = _codes(worker, pixel, rng.uniform(0, length, hits))
            draw = np.random.default_rng([c, pixel]) if dither else None
            stamps.append(np.sort(worker.calibrate_codes(pixel, codes, draw)))
        step1._accumulate_pair(stamps[0], stamps[1], 20001.0, bins, hist)
    return bins, hist


def _comb_chi2(bins, hist):
    """Return chi2/dof of the histogram folded on 2.5 ns, against flat.

    About 1 without a comb, far above with one.
    """
    phase = np.round((bins[:-1] + 20000.0) / BW).astype(int) % 140
    folded = np.bincount(phase, weights=hist, minlength=140)
    expected = folded.mean()
    return float(np.sum((folded - expected) ** 2 / expected) / 139)


def test_dither_removes_the_comb_of_random_photons(step1, worker):
    plain = _comb_chi2(*_histogram(step1, worker, np.random.default_rng(1), False))
    dithered = _comb_chi2(*_histogram(step1, worker, np.random.default_rng(1), True))
    assert plain > 5.0
    assert dithered < 1.5


def test_dithered_times_stay_inside_their_code(worker):
    pixel = PAIR[0]
    codes = np.arange(0, 140 * 3)
    plain = worker.calibrate_codes(pixel, codes)
    dithered = worker.calibrate_codes(pixel, codes, np.random.default_rng(0))
    width = worker.code_widths[pixel, codes % 140]
    assert np.all(dithered <= plain)
    assert np.all(dithered >= plain - width)
    np.testing.assert_allclose(worker.code_widths[pixel].sum(), 2500.0)


def _run(step1, path, worker_id=0, num_of_chunks=1, **kw):
    args = dict(
        pixels=[list(range(0, 8)), list(range(0, 40))],
        worker_id=worker_id,
        num_of_chunks=num_of_chunks,
        daughterboard_number=DB,
        motherboard_number=MB,
        firmware_version=FW,
        params_dir=str(daplis_params_dir()),
        timestamps=50,
        range_left=-20000.0,
        range_right=20000.0,
        dither=True,
    )
    args.update(kw)
    return step1.DirectHistogramWorker().process_to_histograms(str(path), **args)


def _load(npy):
    return np.load(npy, allow_pickle=True).item()


def test_dithered_run_is_reproducible_and_split_independent(step1, tmp_path, rng):
    for i in range(3):
        write_dat(tmp_path / f"f{i:03d}.dat", rng, cycles=3, timestamps=50)
    plain = _load(_run(step1, tmp_path, dither=False))
    once = _run(step1, tmp_path)
    assert "0-7x0-39_dither" in once
    once = _load(once)
    again = _load(_run(step1, tmp_path))
    split = {}
    for k in range(2):
        for key, entry in _load(_run(step1, tmp_path, k, 2)).items():
            split[key] = split.get(key, 0) + entry["counts"].astype(np.int64)

    assert set(once) == set(again) == set(split)
    for key in once:
        np.testing.assert_array_equal(once[key]["counts"], again[key]["counts"])
        np.testing.assert_array_equal(once[key]["counts"], split[key])
    # Dither moves photons by less than one code: some deltas change bins,
    # the totals barely move
    total = sum(int(e["counts"].sum()) for e in once.values())
    total_plain = sum(int(e["counts"].sum()) for e in plain.values())
    assert abs(total / total_plain - 1) < 0.01
    assert any(not np.array_equal(once[k]["counts"], plain[k]["counts"]) for k in plain)
    # Another seed is another draw
    other = _load(_run(step1, tmp_path, dither_seed=1))
    assert any(not np.array_equal(once[k]["counts"], other[k]["counts"]) for k in once)


def test_steps_find_the_dithered_folder(step1, tmp_path):
    step2 = load_worker("2_worker_merger.py")
    config = {"common": {"pixels_left": "0-7", "pixels_right": "0-39"}}
    assert step2._pixel_dirname(config) == "0-7x0-39"
    config["common"]["dither"] = True
    assert step2._pixel_dirname(config) == "0-7x0-39_dither"


def test_dither_in_the_step_1_section_is_refused(tmp_path, rng):
    from .conftest import run_script, write_config

    base = tmp_path / "base"
    (base / "data").mkdir(parents=True)
    write_dat(base / "data" / "f000.dat", rng, cycles=2, timestamps=50)
    write_config(tmp_path, base, step1_histogram_builder={"dither": True})
    r = run_script("1_worker_histogram_builder.py", tmp_path)
    assert r.returncode != 0 and "'common'" in r.stderr

    write_config(tmp_path, base, common={"dither": True})
    r = run_script("1_worker_histogram_builder.py", tmp_path)
    assert r.returncode == 0, r.stdout + r.stderr
    meta = base / "data/histogram_data/0-7x0-39_dither/histograms_0.meta.json"
    assert json.loads(meta.read_text())["dither"] == [True, 0]
