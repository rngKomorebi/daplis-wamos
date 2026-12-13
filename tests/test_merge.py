"""Step 2 and the final merge: which worker files they take, and what they write."""

import json
import os
import pickle

import numpy as np
import pytest

from .conftest import DB, FW, MB, daplis_params_dir, load_worker, write_dat

T = 50
LEFT, RIGHT = list(range(0, 8)), list(range(0, 40))


@pytest.fixture(scope="module")
def step1():
    return load_worker("1_worker_histogram_builder.py")


@pytest.fixture(scope="module")
def step2():
    return load_worker("2_worker_merger.py")


@pytest.fixture(scope="module")
def final_merge():
    return load_worker("_2_worker_final_merge.py")


@pytest.fixture(scope="module")
def step3():
    return load_worker("3_worker_fit_lmfit.py")


def _build(step1, path, num_workers, workers=None, **kw):
    """Run step 1 for `workers` (default: all) of a `num_workers` run."""
    for k in range(num_workers) if workers is None else workers:
        args = dict(
            pixels=[LEFT, RIGHT],
            worker_id=k,
            num_of_chunks=num_workers,
            daughterboard_number=DB,
            motherboard_number=MB,
            firmware_version=FW,
            params_dir=str(daplis_params_dir()),
            timestamps=T,
            range_left=-20000.0,
            range_right=20000.0,
        )
        args.update(kw)
        step1.DirectHistogramWorker().process_to_histograms(str(path), **args)
    return path / "histogram_data" / "0-7x0-39"


def _sum_files(paths):
    total = {}
    for p in paths:
        for key, entry in np.load(p, allow_pickle=True).item().items():
            total[key] = total.get(key, 0) + entry["counts"].astype(np.int64)
    return total


@pytest.fixture
def data(tmp_path, rng):
    for i in range(4):
        write_dat(tmp_path / f"f{i:03d}.dat", rng, cycles=3, timestamps=T)
    return tmp_path


def test_newest_run_is_merged_and_old_files_are_left_out(step1, step2, data):
    hdir = _build(step1, data, 4)
    expected = _sum_files(sorted(hdir.glob("histograms_*.npy")))
    # A 2-worker run of other settings afterwards, into the same folder:
    # its two files must not be summed with the four old ones.
    _build(step1, data, 2, delta_window=30000.0)
    merged = step2.merge_histograms(str(hdir))
    out = np.load(merged, allow_pickle=True).item()
    new = _sum_files([hdir / "histograms_0.npy", hdir / "histograms_1.npy"])
    assert set(out) == set(new)
    for key in new:
        np.testing.assert_array_equal(out[key]["counts"], new[key])
    # The old run summed alone gives the same totals (same data, the
    # window only has to reach the range), so nothing was counted twice.
    assert sum(v.sum() for v in expected.values()) == sum(
        int(e["counts"].sum()) for e in out.values()
    )


def test_missing_worker_stops_the_merge(step1, step2, data):
    hdir = _build(step1, data, 3, workers=[0, 2])
    with pytest.raises(RuntimeError, match=r"no output from workers \[1\]"):
        step2.merge_histograms(str(hdir))


def test_truncated_worker_file_stops_the_merge(step1, step2, data):
    hdir = _build(step1, data, 2)
    npy = hdir / "histograms_1.npy"
    raw = npy.read_bytes()
    npy.write_bytes(raw[: len(raw) // 2])
    with pytest.raises(RuntimeError, match=r"damaged files from workers \[1\]"):
        step2.merge_histograms(str(hdir))


def test_file_without_meta_is_ignored(step1, step2, data):
    hdir = _build(step1, data, 1)
    (hdir / "histograms_7.npy").write_bytes(b"not a step-1 file")
    sel = step2._select_worker_files(str(hdir))
    assert [k for k, _ in sel["files"]] == [0]
    assert any(name == "histograms_7.npy" for name, _ in sel["ignored"])
    step2.merge_histograms(str(hdir))


def test_unreadable_file_of_the_right_size_stops_the_merge(step1, step2, data):
    hdir = _build(step1, data, 1)
    npy = hdir / "histograms_0.npy"
    npy.write_bytes(b"\0" * npy.stat().st_size)
    with pytest.raises((pickle.UnpicklingError, ValueError, EOFError)):
        step2.merge_histograms(str(hdir))


def test_different_bin_edges_stop_the_merge(step1, step2, data):
    hdir = _build(step1, data, 2)
    npy = hdir / "histograms_1.npy"
    d = np.load(npy, allow_pickle=True).item()
    shifted = next(iter(d.values()))["bins"] + 5.0
    for entry in d.values():
        entry["bins"] = shifted
    with open(npy, "wb") as fh:
        np.save(fh, d)
    meta_path = hdir / "histograms_1.meta.json"
    meta = json.loads(meta_path.read_text())
    meta["npy_bytes"] = npy.stat().st_size
    meta_path.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="Bin edges"):
        step2.merge_histograms(str(hdir))


def test_side_files_are_used_only_when_they_match(step1, step2, step3, data):
    hdir = _build(step1, data, 2)
    merged = step2.merge_histograms(str(hdir))
    as_dict = np.load(merged, allow_pickle=True).item()

    rows = step3._open_merged(merged)
    assert isinstance(rows, step3._MergedRows)
    assert list(rows) == list(as_dict)
    for key in as_dict:
        np.testing.assert_array_equal(rows[key]["counts"], as_dict[key]["counts"])

    del rows  # releases the memory map (Windows locks a mapped file)

    # A counts file the index does not describe (a crash between the two
    # writes) is never read under the index's labels: back to the dict.
    stem = merged[: -len(".npy")]
    counts = np.load(stem + ".counts.npy")
    np.save(stem + ".counts.npy", counts[::-1].copy())
    fallback = step3._open_merged(merged)
    assert isinstance(fallback, dict)


def test_final_merge_matches_step_2(step1, step2, final_merge, step3, data):
    hdir = _build(step1, data, 2)
    merged = np.load(step2.merge_histograms(str(hdir)), allow_pickle=True).item()
    npz = final_merge.merge_on_cluster(str(hdir))
    rows = step3._open_merged(npz)
    assert sorted(rows) == sorted(k for k, v in merged.items() if v["counts"].any())
    for key in rows:
        np.testing.assert_array_equal(rows[key]["counts"], merged[key]["counts"])
    assert not any(name.endswith(".part") for name in os.listdir(os.path.dirname(npz)))


def test_final_merge_refuses_an_incomplete_run(step1, final_merge, data):
    hdir = _build(step1, data, 3, workers=[0, 1])
    with pytest.raises(SystemExit):
        final_merge.merge_on_cluster(str(hdir))
