"""Every script run the way the master app runs it, on a tiny dataset.

One pass through the whole pipeline (step 1 on two workers, step 2, step 3
on two workers, fit_combined, the final merge, step 4, step 3 on step 4's
output, step 5) and the error paths that must end in a non-zero exit.
"""

import pickle

import numpy as np
import pytest

from .conftest import run_script, write_config, write_dat

T = 50


def _ok(result):
    assert result.returncode == 0, result.stdout + result.stderr
    return result


@pytest.fixture(scope="module")
def pipeline(tmp_path_factory):
    """Run the pipeline once; every test below reads what it left behind."""
    root = tmp_path_factory.mktemp("pipeline")
    base = root / "base"
    data = base / "data"
    data.mkdir(parents=True)
    rng = np.random.default_rng(3)
    for i in range(3):
        write_dat(data / f"f{i:03d}.dat", rng, cycles=12, timestamps=T)
    write_config(
        root,
        base,
        step1_histogram_builder={"range_left": -20000.0, "range_right": 20000.0},
        step3_fit_lmfit={
            "fit_range_left": -3000,
            "fit_range_right": 3000,
            "correct_histogram": False,
            "coarse_factor": 8,
        },
        fit_combined={
            "combine_pairs": {"left": "4-5", "right": "30-31"},
            "correct_histogram": False,
            "coarse_factor": 8,
        },
        step4_combine_datasets={"data_folders": ["data"], "combined_name": "both"},
        step5_collect_fits={"scope": "all", "hist2d": [["mu", "sigma"]]},
    )
    runs = {}
    runs["step1"] = [
        _ok(run_script("1_worker_histogram_builder.py", root, k, 2)) for k in range(2)
    ]
    runs["step2"] = _ok(run_script("2_worker_merger.py", root))
    runs["step3"] = [
        _ok(run_script("3_worker_fit_lmfit.py", root, k, 2)) for k in range(2)
    ]
    runs["combined"] = _ok(run_script("_3_worker_fit_combined.py", root))
    runs["final"] = _ok(run_script("_2_worker_final_merge.py", root))
    runs["step4"] = _ok(run_script("4_worker_combine.py", root))
    runs["step5"] = _ok(run_script("5_worker_collect_fits.py", root))
    return root, base, data, runs


def test_every_step_writes_its_outputs(pipeline):
    _, _, data, _ = pipeline
    pix = data / "histogram_data" / "0-7x0-39"
    merged = pix / "merged_histogram_data"
    assert (merged / "histograms_merged_0.npy").is_file()
    assert (merged / "final_histograms.npz").is_file()
    summaries = list((merged / "results" / "fits" / "lmfit").glob("*_fit_summary.pkl"))
    assert len(summaries) > 100
    assert (merged / "results/fits/lmfit/5_30_lmfit.png").is_file()
    combined = merged / "results" / "fits" / "lmfit_combined"
    with open(combined / "combined_fit_summary.pkl", "rb") as fh:
        summary = pickle.load(fh)
    assert summary["combined"]["n_pairs"] == 4
    collected = data / "histogram_data" / "results" / "fits" / "lmfit_collected"
    with open(collected / "fit_summary_all.pkl", "rb") as fh:
        table = pickle.load(fh)
    assert table["meta"]["n_pairs"] == len(summaries)
    assert (collected / "fit_summary_all_map_C.png").is_file()


def test_step_4_output_can_be_fitted(pipeline):
    root, base, _, _ = pipeline
    combined = base / "combined" / "both" / "histogram_data" / "0-7x0-39"
    npz = combined / "merged_histogram_data" / "final_histograms.npz"
    assert npz.is_file()
    write_config(
        root,
        base,
        common={"data_folder": "combined/both"},
        step3_fit_lmfit={
            "fit_range_left": -3000,
            "fit_range_right": 3000,
            "correct_histogram": False,
            "coarse_factor": 8,
            "save_plots": False,
        },
    )
    r = _ok(run_script("3_worker_fit_lmfit.py", root))
    assert "final_histograms.npz" in r.stdout
    fits = combined / "merged_histogram_data" / "results" / "fits" / "lmfit"
    assert (fits / "5_30_fit_summary.pkl").is_file()
    assert not (fits / "5_30_lmfit.png").exists()


@pytest.mark.parametrize(
    "script",
    [
        "2_worker_merger.py",
        "_2_worker_final_merge.py",
        "3_worker_fit_lmfit.py",
        "_3_worker_fit_combined.py",
        "4_worker_combine.py",
        "5_worker_collect_fits.py",
        "worker_senpop_combiner.py",
    ],
)
def test_missing_input_ends_in_an_error(script, tmp_path):
    base = tmp_path / "base"
    (base / "data").mkdir(parents=True)
    write_config(tmp_path, base)
    r = run_script(script, tmp_path)
    assert r.returncode != 0, r.stdout + r.stderr


def test_unknown_columns_end_in_an_error(pipeline):
    root, base, _, _ = pipeline
    write_config(root, base, fit_combined={"combine_pairs": ["200_201"]})
    r = run_script("_3_worker_fit_combined.py", root)
    assert r.returncode == 1
    assert "none of the requested columns" in r.stdout


def test_missing_base_dir_is_an_error(tmp_path):
    write_config(tmp_path, tmp_path, common={"base_dir": ""})
    r = run_script("2_worker_merger.py", tmp_path)
    assert r.returncode != 0
    assert "base_dir" in r.stdout + r.stderr
