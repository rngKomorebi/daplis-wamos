"""Step 1 (1_worker_histogram_builder.py) against an independent reference.

The reference decodes the raw words with plain numpy, applies the worker's own
calibration matrices, takes every pairwise difference by brute force and bins
them with np.histogram. Step 1 must give the same counts in every bin.
"""

import os

import numpy as np
import pytest

from .conftest import daplis_params_dir, load_worker, write_dat

T = 50  # timestamps per TDC per cycle
DB, MB, FW = "B7d", "#28", "2212b"
RANGE = (-25000.0, 25000.0)


@pytest.fixture(scope="module")
def step1():
    return load_worker("1_worker_histogram_builder.py")


def _reference(files, pixels, worker, window, cycle_length):
    """Brute-force histograms for every pair q < w, q in left, w in right."""
    left, right = pixels
    hists = {}
    for f in files:
        raw = np.fromfile(f, dtype=np.uint32).reshape(-1, 65, T)
        stamps = {}
        for p in sorted(set(left) | set(right)):
            tdc, pos = p // 4, p % 4  # 2212b layout
            row = raw[:, tdc, :]
            cyc, _ = np.nonzero(
                (row >= 0x80000000) & (((row >> 28) & 0x3) == pos)
            )
            code = (row[(row >= 0x80000000) & (((row >> 28) & 0x3) == pos)]
                    & 0xFFFFFFF).astype(np.int64)
            t = (
                (code // 140) * 2500
                + worker.calibration_matrix[p, code % 140]
                + worker.offset_array[p]
                + cyc.astype(np.int64) * int(cycle_length)
            )
            stamps[p] = np.sort(t.astype(np.float64))
        for q in left:
            for w in right:
                if w <= q:
                    continue
                d = (stamps[w][None, :] - stamps[q][:, None]).ravel()
                d = d[np.abs(d) <= window]
                h, _ = np.histogram(d, worker.bins)
                hists[f"{q}_{w}"] = hists.get(f"{q}_{w}", 0) + h
    return {k: v for k, v in hists.items() if np.any(v)}


def test_histograms_match_brute_force_reference(step1, tmp_path, rng):
    for i in range(2):
        write_dat(tmp_path / f"f{i:03d}.dat", rng, cycles=8, timestamps=T)
    files = sorted(str(p) for p in tmp_path.glob("*.dat"))

    worker = step1.DirectHistogramWorker(str(tmp_path), {})
    worker.process_to_histograms(
        str(tmp_path),
        pixels=[list(range(0, 8)), list(range(0, 40))],
        worker_id=0,
        num_of_chunks=1,
        daughterboard_number=DB,
        motherboard_number=MB,
        firmware_version=FW,
        params_dir=str(daplis_params_dir()),
        timestamps=T,
        delta_window=50e3,
        range_left=RANGE[0],
        range_right=RANGE[1],
    )

    out_dir = tmp_path / "histogram_data" / "0-7x0-39"
    assert sorted(os.listdir(out_dir)) == ["histograms_0.npy"]  # no .part left
    out = np.load(out_dir / "histograms_0.npy", allow_pickle=True).item()

    # Masked pixels are gone from both groups, as step 1 does it
    mask = set(np.genfromtxt(daplis_params_dir() / "masks" / f"mask_{DB}_{MB}.txt").astype(int))
    left = [p for p in range(0, 8) if p not in mask]
    right = [p for p in range(0, 40) if p not in mask]

    cycle_length = step1.DirectHistogramWorker.estimate_cycle_length(
        step1.DirectHistogramWorker.read_raw(files[0], T)
    )
    window = min(50e3, max(abs(RANGE[0]), abs(RANGE[1])) + 1.0)
    ref = _reference(files, [left, right], worker, window, cycle_length)

    assert set(out) == set(ref)
    for key, counts in ref.items():
        assert out[key]["counts"].dtype == np.int32
        np.testing.assert_array_equal(out[key]["counts"], counts, err_msg=key)
        np.testing.assert_array_equal(out[key]["bins"], worker.bins)
    # The injected pair carries a peak well above its neighbours
    assert out["5_30"]["counts"].max() > 3 * np.median(out["5_30"]["counts"])


def test_bins_are_tdc_width_and_end_on_range(step1):
    worker = step1.DirectHistogramWorker("", {})
    worker.initialize_histograms([[0], [1]], *RANGE)
    widths = np.diff(worker.bins)
    assert worker.bins[0] == RANGE[0] and worker.bins[-1] == RANGE[1]
    assert widths.size == 2800
    np.testing.assert_allclose(widths, 2500 / 140, rtol=1e-9)


def test_pairs_are_lower_left_higher_right(step1):
    worker = step1.DirectHistogramWorker("", {})
    worker.initialize_histograms([[3, 5], [0, 4, 5, 9]], *RANGE)
    assert worker.pair_keys == ["3_4", "3_5", "3_9", "5_9"]
