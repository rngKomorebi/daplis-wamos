"""Sensor population: counts per pixel and rates from the sums of a whole run.

The cases that broke the cluster run: a chunk whose last file holds no valid
timestamp (negative rates with daplis 1.4.0) or only part of the cycles
(rates too high with every released daplis), a run with no valid data, a
missing worker, and files left over from an earlier run.
"""

import numpy as np
import pytest

from .conftest import (
    DB,
    FW,
    MB,
    daplis_params_dir,
    load_worker,
    run_script,
    write_config,
    write_dat,
)

T = 50


@pytest.fixture(scope="module")
def builder():
    return load_worker("worker_senpop_builder.py")


@pytest.fixture(scope="module")
def combiner():
    return load_worker("worker_senpop_combiner.py")


def _build(builder, data, num_workers, workers=None):
    for k in range(num_workers) if workers is None else workers:
        builder.build_senpop(
            str(data), k, num_workers, DB, MB, FW, T, str(daplis_params_dir())
        )


def _combined(combiner, data):
    files, n, missing, _ = combiner.select_run(data / "senpop_data")
    assert not missing
    return combiner.combine(files)


def _rate(data, files, max_code):
    """Rate by hand: counts / (cycles x window) over the given files."""
    counts = np.zeros(256)
    cycles = 0
    for f in files:
        raw = np.fromfile(data / f, dtype=np.uint32).reshape(-1, 65, T)
        cycles += raw.shape[0]
        for tdc in range(64):
            v = raw[:, tdc, :].ravel()
            v = v[v >= 0x80000000]
            np.add.at(counts, tdc * 4 + ((v >> 28) & 3).astype(int), 1)
    mask = np.genfromtxt(daplis_params_dir() / "masks" / f"mask_{DB}_{MB}.txt")
    counts[mask.astype(int)] = 0
    return counts / (cycles * int(max_code * 2500 / 140) * 1e-12)


def test_counts_match_daplis(builder, tmp_path, rng):
    from daplis.functions import sensor_plot

    for i in range(3):
        write_dat(tmp_path / f"f{i:03d}.dat", rng, cycles=5, timestamps=T)
    _build(builder, tmp_path, 1)
    d = np.load(tmp_path / "senpop_data" / "0_senpop_numbers.npy", allow_pickle=True)
    d = d.item()
    files = sorted(str(p) for p in tmp_path.glob("*.dat"))
    expected = sensor_plot.collect_data_and_apply_mask(files, DB, MB, FW, T)
    np.testing.assert_array_equal(d["timestamps"], expected)
    assert d["n_cycles"] == 15


@pytest.mark.parametrize("last", ["empty", "short"])
def test_odd_last_file_does_not_bend_the_rates(builder, combiner, tmp_path, rng, last):
    for i in range(3):
        write_dat(tmp_path / f"f{i:03d}.dat", rng, cycles=8, timestamps=T)
    if last == "empty":
        write_dat(tmp_path / "f003.dat", rng, cycles=8, timestamps=T, valid=False)
    else:
        write_dat(tmp_path / "f003.dat", rng, cycles=2, timestamps=T)
    _build(builder, tmp_path, 2)  # worker 1 holds f002 and the odd f003
    out = _combined(combiner, tmp_path)

    good = ["f000.dat", "f001.dat", "f002.dat"]
    used = good if last == "empty" else good + ["f003.dat"]
    max_code = max(
        int((v[v >= 0x80000000] & 0xFFFFFFF).max())
        for v in (np.fromfile(tmp_path / f, dtype=np.uint32) for f in used)
    )
    np.testing.assert_allclose(out["average_rate"], _rate(tmp_path, used, max_code))
    assert np.all(out["average_rate"] >= 0)
    if last == "empty":
        assert out["empty_files"] == ["f003.dat"]
    # Every file holds the same light: the rate of the live pixels is the
    # same with and without the odd file, to within the noise.
    live = out["average_rate"] > 0
    reference = _rate(tmp_path, good, max_code)
    ratio = out["average_rate"][live].sum() / reference[live].sum()
    assert 0.95 < ratio < 1.05


def test_no_valid_data_is_an_error(builder, combiner, tmp_path, rng):
    for i in range(2):
        write_dat(tmp_path / f"f{i:03d}.dat", rng, cycles=3, timestamps=T, valid=False)
    _build(builder, tmp_path, 2)
    files, _, _, _ = combiner.select_run(tmp_path / "senpop_data")
    with pytest.raises(ValueError, match="No valid timestamp"):
        combiner.combine(files)


def test_missing_worker_and_old_files(builder, combiner, tmp_path, rng):
    for i in range(4):
        write_dat(tmp_path / f"f{i:03d}.dat", rng, cycles=3, timestamps=T)
    # An earlier 4-worker run, then a 2-worker run missing worker 1
    _build(builder, tmp_path, 4)
    _build(builder, tmp_path, 2, workers=[0])
    (tmp_path / "senpop_data" / "notes_senpop_numbers.npy").write_bytes(b"x")
    files, n, missing, notes = combiner.select_run(tmp_path / "senpop_data")
    assert n == 2 and missing == [1]
    assert any("another builder run" in note for note in notes)
    assert any("not a builder file name" in note for note in notes)

    # Once worker 1 is there, the run is whole and the old files stay out
    _build(builder, tmp_path, 2, workers=[1])
    files, n, missing, _ = combiner.select_run(tmp_path / "senpop_data")
    assert sorted(files) == [0, 1] and not missing
    total = combiner.combine(files)["timestamps"].sum()
    one_worker = tmp_path / "one"
    one_worker.mkdir()
    for f in sorted(tmp_path.glob("*.dat")):
        (one_worker / f.name).write_bytes(f.read_bytes())
    _build(builder, one_worker, 1)
    assert total == _combined(combiner, one_worker)["timestamps"].sum()


def test_combiner_script_exits_1_on_a_missing_worker(builder, tmp_path, rng):
    base = tmp_path / "base"
    data = base / "data"
    data.mkdir(parents=True)
    for i in range(2):
        write_dat(data / f"f{i:03d}.dat", rng, cycles=3, timestamps=T)
    _build(builder, data, 2, workers=[0])
    write_config(tmp_path, base)
    r = run_script("worker_senpop_combiner.py", tmp_path)
    assert r.returncode == 1
    assert "wrote no file" in r.stdout

    _build(builder, data, 2, workers=[1])
    r = run_script("worker_senpop_combiner.py", tmp_path)
    assert r.returncode == 0, r.stdout + r.stderr
    assert (data / "senpop_data" / "senpop_combined_data.pkl").is_file()
