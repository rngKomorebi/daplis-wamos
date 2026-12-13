"""Step 1 (1_worker_histogram_builder.py) against an independent reference.

The reference decodes the raw words with daplis' own unpacker, calibrates
them with daplis' own loader, takes every difference between two hits of the
same cycle by brute force and bins them with np.histogram. Nothing in it
comes from the worker, so a wrong calibration, offset, cycle step, layout or
worker split in step 1 shows up as a mismatch.
"""

import json
import os

import numpy as np
import pytest

from .conftest import (
    DB,
    FW,
    MB,
    daplis_params_dir,
    load_worker,
    pixel_position,
    run_script,
    write_config,
    write_dat,
)

T = 50  # timestamps per TDC per cycle
RANGE = (-25000.0, 25000.0)
LEFT, RIGHT = list(range(0, 8)), list(range(0, 40))


@pytest.fixture(scope="module")
def step1():
    return load_worker("1_worker_histogram_builder.py")


def _mask():
    return set(
        np.genfromtxt(daplis_params_dir() / "masks" / f"mask_{DB}_{MB}.txt").astype(int)
    )


def _reference(files, left, right, firmware=FW, header=False):
    """Brute-force histograms of every pair q < w, q in left, w in right."""
    from daplis.functions import calibrate, unpack

    cal, offsets = calibrate.load_calibration_data(
        str(daplis_params_dir() / "calibration_data"), DB, MB, firmware, True
    )
    bins = np.append(np.arange(RANGE[0], RANGE[1], 2500 / 140), RANGE[1])
    hists = {}
    for f in files:
        if header:  # strip the two absolute-timestamp words of every cycle
            raw = np.fromfile(f, dtype=np.uint32).reshape(-1, 65 * T + 2)[:, 2:]
            f = str(f) + ".plain"
            raw.tofile(f)
        pixels_, stamps_ = unpack.unpack_binary_data(f, DB, MB, firmware, T)
        stamps = {}
        for p in sorted(set(left) | set(right)):
            tdc, pos = pixel_position(p, firmware)
            col = np.flatnonzero((pixels_[tdc] == pos) & (stamps_[tdc] >= 0))
            code = stamps_[tdc][col]
            t = (code // 140) * 2500 + cal[p, code % 140] + offsets[p]
            stamps[p] = (col // T, t.astype(np.float64))
        for q in left:
            for w in right:
                if w <= q:
                    continue
                (cq, tq), (cw, tw) = stamps[q], stamps[w]
                same_cycle = cq[:, None] == cw[None, :]
                d = (tw[None, :] - tq[:, None])[same_cycle]
                h, _ = np.histogram(d, bins)
                hists[f"{q}_{w}"] = hists.get(f"{q}_{w}", 0) + h
    return {k: v for k, v in hists.items() if np.any(v)}, bins


def _run(step1, path, worker_id=0, num_of_chunks=1, **kw):
    worker = step1.DirectHistogramWorker()
    args = dict(
        pixels=[LEFT, RIGHT],
        worker_id=worker_id,
        num_of_chunks=num_of_chunks,
        daughterboard_number=DB,
        motherboard_number=MB,
        firmware_version=FW,
        params_dir=str(daplis_params_dir()),
        timestamps=T,
        delta_window=50e3,
        range_left=RANGE[0],
        range_right=RANGE[1],
    )
    args.update(kw)
    out = worker.process_to_histograms(str(path), **args)
    return worker, out


def _load(path):
    return np.load(path, allow_pickle=True).item()


def _assert_matches(out, ref, bins):
    assert set(out) == set(ref)
    for key, counts in ref.items():
        assert out[key]["counts"].dtype == np.int32
        np.testing.assert_array_equal(out[key]["counts"], counts, err_msg=key)
        np.testing.assert_array_equal(out[key]["bins"], bins)


def test_histograms_match_brute_force_reference(step1, tmp_path, rng):
    for i in range(2):
        write_dat(tmp_path / f"f{i:03d}.dat", rng, cycles=8, timestamps=T)
    files = sorted(str(p) for p in tmp_path.glob("*.dat"))

    _, npy = _run(step1, tmp_path)

    out_dir = tmp_path / "histogram_data" / "0-7x0-39"
    # no .part left; the meta file comes with the histograms
    assert sorted(os.listdir(out_dir)) == ["histograms_0.meta.json", "histograms_0.npy"]
    out = _load(npy)

    mask = _mask()
    left = [p for p in LEFT if p not in mask]
    right = [p for p in RIGHT if p not in mask]
    ref, bins = _reference(files, left, right)
    _assert_matches(out, ref, bins)
    # The injected pair carries a peak well above its neighbours
    assert out["5_30"]["counts"].max() > 3 * np.median(out["5_30"]["counts"])


def test_unsorted_rows_and_2212s_layout(step1, tmp_path, rng):
    for i in range(2):
        write_dat(
            tmp_path / f"f{i:03d}.dat",
            rng,
            cycles=6,
            timestamps=T,
            firmware="2212s",
            shuffle=True,
        )
    files = sorted(str(p) for p in tmp_path.glob("*.dat"))
    _, npy = _run(step1, tmp_path, firmware_version="2212s", apply_mask=False)
    ref, bins = _reference(files, LEFT, RIGHT, firmware="2212s")
    _assert_matches(_load(npy), ref, bins)


def test_workers_together_equal_one_worker(step1, tmp_path, rng):
    for i in range(5):
        write_dat(tmp_path / f"f{i:03d}.dat", rng, cycles=4, timestamps=T)
    _, single = _run(step1, tmp_path)
    single = _load(single)

    total = {}
    seen_files = []
    for k in range(3):
        _, npy = _run(step1, tmp_path, worker_id=k, num_of_chunks=3)
        meta = json.loads(open(npy[: -len(".npy")] + ".meta.json").read())
        seen_files.append(meta["n_files"])
        for key, entry in _load(npy).items():
            total[key] = total.get(key, 0) + entry["counts"].astype(np.int64)
    assert seen_files == [2, 2, 1]
    assert set(total) == set(single)
    for key in single:
        np.testing.assert_array_equal(total[key], single[key]["counts"], err_msg=key)


def test_absolute_timestamp_header_and_part_cycle(step1, tmp_path, rng):
    plain, special = tmp_path / "plain", tmp_path / "special"
    plain.mkdir()
    special.mkdir()
    seed = 7
    write_dat(plain / "f000.dat", np.random.default_rng(seed), cycles=5, timestamps=T)
    write_dat(
        special / "f000.dat",
        np.random.default_rng(seed),
        cycles=5,
        timestamps=T,
        header=True,
    )
    write_dat(
        special / "f001.dat",
        np.random.default_rng(seed),
        cycles=5,
        timestamps=T,
        extra_words=123,
    )
    write_dat(plain / "f001.dat", np.random.default_rng(seed), cycles=5, timestamps=T)
    _, a = _run(step1, plain)
    # The header file is recognised from its size; the part cycle is dropped
    _, b = _run(step1, special)
    a, b = _load(a), _load(b)
    assert set(a) == set(b)
    for key in a:
        np.testing.assert_array_equal(a[key]["counts"], b[key]["counts"])


def test_file_without_valid_timestamps(step1, tmp_path, rng):
    write_dat(tmp_path / "f000.dat", rng, cycles=4, timestamps=T, valid=False)
    write_dat(tmp_path / "f001.dat", rng, cycles=4, timestamps=T)
    files = sorted(str(p) for p in tmp_path.glob("*.dat"))
    _, npy = _run(step1, tmp_path, apply_mask=False)
    ref, bins = _reference(files, LEFT, RIGHT)
    _assert_matches(_load(npy), ref, bins)
    meta = json.loads(open(npy[: -len(".npy")] + ".meta.json").read())
    assert meta["empty_files"] == ["f000.dat"]


@pytest.mark.parametrize(
    "deltas",
    [[-25000.0, -24999.0, 0.0, 24982.15, 25000.0, 25000.5], [-25000.5, 3.0]],
)
def test_accumulate_pair_matches_np_histogram_on_the_edges(step1, deltas):
    edges = np.append(np.arange(RANGE[0], RANGE[1], 2500 / 140), RANGE[1])
    ts_q = np.array([1e6])
    ts_w = np.sort(ts_q[0] + np.array(deltas))
    row = np.zeros(edges.size - 1, dtype=np.int32)
    step1._accumulate_pair(ts_q, ts_w, 60000.0, edges, row)
    expected, _ = np.histogram(ts_w - ts_q[0], edges)
    np.testing.assert_array_equal(row, expected)


def test_bins_are_tdc_width_and_end_on_range(step1):
    worker = step1.DirectHistogramWorker()
    worker.initialize_histograms([[0], [1]], *RANGE)
    widths = np.diff(worker.bins)
    assert worker.bins[0] == RANGE[0] and worker.bins[-1] == RANGE[1]
    assert widths.size == 2800
    np.testing.assert_allclose(widths, 2500 / 140, rtol=1e-9)


def test_pairs_are_lower_left_higher_right(step1):
    worker = step1.DirectHistogramWorker()
    worker.initialize_histograms([[3, 5], [0, 4, 5, 9]], *RANGE)
    assert worker.pair_keys == ["3_4", "3_5", "3_9", "5_9"]


def test_left_group_above_right_group_is_an_error(step1):
    worker = step1.DirectHistogramWorker()
    with pytest.raises(ValueError, match="No pixel pairs"):
        worker.initialize_histograms([[100, 110], [0, 50]], *RANGE)


def test_mask_file_is_found_by_exact_name(step1, tmp_path):
    (tmp_path / "masks").mkdir()
    (tmp_path / "masks" / "mask_B7d_#28.txt").write_text("3\n4\n")
    assert list(step1._load_mask("B7d", "#28", tmp_path)) == [3, 4]
    assert list(step1._load_mask("B7d", "#2", tmp_path)) == []


def test_overflow_guard_and_memory_budget(step1, tmp_path, rng):
    write_dat(tmp_path / "f000.dat", rng, cycles=4, timestamps=T)
    worker = step1.DirectHistogramWorker()
    worker.COUNT_LIMIT = 0  # any count trips it
    with pytest.raises(OverflowError):
        worker.process_to_histograms(
            str(tmp_path),
            pixels=[LEFT, RIGHT],
            worker_id=0,
            num_of_chunks=1,
            daughterboard_number=DB,
            motherboard_number=MB,
            firmware_version=FW,
            params_dir=str(daplis_params_dir()),
            timestamps=T,
            range_left=RANGE[0],
            range_right=RANGE[1],
        )
    with pytest.raises(MemoryError):
        _run(step1, tmp_path, mem_budget_mb=10)


def test_no_dat_files_is_an_error(step1, tmp_path):
    with pytest.raises(FileNotFoundError):
        _run(step1, tmp_path)


def test_main_skip_existing_and_fresh_run(tmp_path, rng):
    base = tmp_path / "base"
    data = base / "data"
    data.mkdir(parents=True)
    for i in range(3):
        write_dat(data / f"f{i:03d}.dat", rng, cycles=3, timestamps=T)
    out_dir = data / "histogram_data" / "0-7x0-39"

    write_config(tmp_path, base, step1_histogram_builder={"range_left": -25000.0})
    for k in range(2):
        r = run_script("1_worker_histogram_builder.py", tmp_path, k, 2)
        assert r.returncode == 0, r.stdout + r.stderr
    first = (out_dir / "histograms_0.npy").stat().st_mtime_ns

    # skip_existing: the finished workers of the same run exit at once
    write_config(
        tmp_path,
        base,
        step1_histogram_builder={"range_left": -25000.0, "skip_existing": True},
    )
    r = run_script("1_worker_histogram_builder.py", tmp_path, 0, 2)
    assert r.returncode == 0 and "skipped" in r.stdout
    assert (out_dir / "histograms_0.npy").stat().st_mtime_ns == first

    # ... but not those of a run with other settings
    write_config(
        tmp_path,
        base,
        step1_histogram_builder={"range_left": -20000.0, "skip_existing": True},
    )
    r = run_script("1_worker_histogram_builder.py", tmp_path, 0, 2)
    assert r.returncode == 0 and "skipped" not in r.stdout

    # fresh_run with one worker removes the files of the 2-worker runs
    write_config(
        tmp_path,
        base,
        step1_histogram_builder={"range_left": -20000.0, "fresh_run": True},
    )
    r = run_script("1_worker_histogram_builder.py", tmp_path, 0, 1)
    assert r.returncode == 0, r.stdout + r.stderr
    assert sorted(os.listdir(out_dir)) == ["histograms_0.meta.json", "histograms_0.npy"]

    # fresh_run and skip_existing together are refused
    write_config(
        tmp_path,
        base,
        step1_histogram_builder={"fresh_run": True, "skip_existing": True},
    )
    r = run_script("1_worker_histogram_builder.py", tmp_path, 0, 1)
    assert r.returncode != 0 and "Pick one" in r.stderr
