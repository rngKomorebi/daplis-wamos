"""The platform handshake every worker carries: config, helpers, worker gating.

Each script holds its own copy of the helpers (the master app ships one file
per node), so these tests are what keeps the copies from drifting apart.
"""

import ast
import json
import os
import subprocess
import sys

import pytest

from .conftest import LIVE_SCRIPTS, WORKERS, load_worker

HELPERS = [
    # the platform handshake, in every script
    "_load_config",
    "_cfg",
    "_parse_range",
    "_to_bool",
    "_range_text",
    "_pixels_tag",
    "_pixel_dirname",
    "_data_root",
    "_data_path",
    "_histogram_dir",
    "_route_outputs",
    "_platform_env",
    # step-1 worker files: steps 1 and 2 and the final merge
    "_run_signature",
    "_read_meta",
    "_write_json_atomic",
    "_worker_file_ok",
    "_select_worker_files",
    # merged-histogram reader, correction and fit: step 3 and fit_combined
    "_find_merged",
    "_open_merged",
    "_gaussian_bckg",
    "_peak_region",
    "_correction_profile",
    "_apply_correction",
    "_fit_peak",
    "_fit_summary_params",
    "_nan_params",
    # raw-file reader and mask: step 1 and the senpop builder
    "read_cycles",
    "_load_mask",
]

# Helpers every script must carry.
EVERYWHERE = HELPERS[:12]

# Scripts that must exit at once on any worker but 0 (README, "single job").
SINGLE_JOB = [
    "2_worker_merger.py",
    "_2_worker_final_merge.py",
    "_3_worker_fit_combined.py",
    "4_worker_combine.py",
    "5_worker_collect_fits.py",
    "worker_senpop_combiner.py",
]


def _helper_sources():
    """Map each helper to {script: normalised AST dump} of every copy."""
    found = {h: {} for h in HELPERS + ["_MergedRows"]}
    for script in LIVE_SCRIPTS:
        tree = ast.parse((WORKERS / script).read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in found:
                if (
                    node.body
                    and isinstance(node.body[0], ast.Expr)
                    and isinstance(getattr(node.body[0], "value", None), ast.Constant)
                ):
                    node.body = node.body[1:]  # docstrings may differ
                found[node.name][script] = ast.dump(node)
    return found


@pytest.mark.parametrize("helper", HELPERS + ["_MergedRows"])
def test_helper_copies_are_identical(helper):
    copies = _helper_sources()[helper]
    assert len(copies) >= 2, f"{helper} is defined in {sorted(copies)} only"
    if helper in EVERYWHERE:
        assert sorted(copies) == LIVE_SCRIPTS, helper
    reference = max(set(copies.values()), key=list(copies.values()).count)
    differing = sorted(s for s, src in copies.items() if src != reference)
    assert not differing, f"{helper} differs in {differing}"


def test_config_json_parses_and_sections_are_described():
    config = json.loads((WORKERS / "config.json").read_text(encoding="utf-8"))
    sections = [k for k, v in config.items() if isinstance(v, dict)]
    assert "common" in sections
    for name in sections:
        if name == "pixel_chunking":
            continue
        assert "_description" in config[name], name


def test_cfg_lookup_order_section_then_common_then_top():
    step3 = load_worker("3_worker_fit_lmfit.py")
    config = {
        "x": "top",
        "common": {"x": "common", "y": "common"},
        "step3_fit_lmfit": {"x": "section"},
        "z": "top",
    }
    assert step3._cfg(config, "x") == "section"
    assert step3._cfg(config, "y") == "common"
    assert step3._cfg(config, "z") == "top"
    assert step3._cfg(config, "missing", 7) == 7


@pytest.mark.parametrize("script", LIVE_SCRIPTS)
@pytest.mark.parametrize(
    "value, expected",
    [
        ("0-3", [0, 1, 2, 3]),
        ("22,23,24", [22, 23, 24]),
        ("0-2,7, 9-10", [0, 1, 2, 7, 9, 10]),
        ("5", [5]),
        (5, [5]),
        ([5, "6"], [5, 6]),
        (None, []),
        ("", []),
    ],
)
def test_parse_range(script, value, expected):
    assert load_worker(script)._parse_range(value) == expected


@pytest.mark.parametrize(
    "left, right, name",
    [
        ("0-26", "0-255", "0-26x0-255"),
        ("0,26", "0-255", "0,26x0-255"),
        ("0,5,26", "0-255", "0,5,26x0-255"),
        ("26,0-3,3", "0-255", "0-3,26x0-255"),
        ("5", "0-255", "5x0-255"),
    ],
)
def test_pixel_dirname_tells_selections_apart(left, right, name):
    step2 = load_worker("2_worker_merger.py")
    config = {"common": {"pixels_left": left, "pixels_right": right}}
    assert step2._pixel_dirname(config) == name


def test_long_pixel_selections_get_a_hashed_name():
    step2 = load_worker("2_worker_merger.py")
    left = ",".join(str(p) for p in range(0, 120, 2))
    a = step2._pixel_dirname({"pixels_left": left, "pixels_right": "0-255"})
    b = step2._pixel_dirname({"pixels_left": left + ",200", "pixels_right": "0-255"})
    assert a.startswith("0-118x0-255_") and len(a) < 40
    assert a != b


def test_data_root_must_be_an_absolute_path(tmp_path):
    step2 = load_worker("2_worker_merger.py")
    with pytest.raises(KeyError):
        step2._data_root({})
    with pytest.raises(ValueError):
        step2._data_root({"base_dir": "relative/folder"})
    config = {"base_dir": str(tmp_path), "data_folder": "d"}
    assert step2._data_path(config) == os.path.join(str(tmp_path), "d")
    other = str(tmp_path / "elsewhere")
    assert step2._data_path(dict(config, data_folder=other)) == other


def test_platform_env_reads_the_four_variables(monkeypatch):
    step2 = load_worker("2_worker_merger.py")
    monkeypatch.setenv("WORKER_ID", "3")
    monkeypatch.setenv("NUM_WORKERS", "7")
    monkeypatch.setenv("LOCAL_OUTPUT_PATH", "L")
    monkeypatch.setenv("GLOBAL_OUTPUT_PATH", "G")
    env = step2._platform_env()
    assert (env["worker_id"], env["num_of_chunks"]) == (3, 7)
    assert (env["local_dir"], env["global_dir"]) == ("L", "G")
    assert env["script_dir"] == os.getcwd()


def test_route_outputs_copies_to_both_folders(tmp_path):
    step2 = load_worker("2_worker_merger.py")
    src = tmp_path / "a.txt"
    src.write_text("x")
    local, glob_ = tmp_path / "local" / "deep", tmp_path / "global"
    step2._route_outputs([src, tmp_path / "missing.txt"], local, glob_, "sub")
    assert (local / "a.txt").read_text() == "x"
    assert (glob_ / "sub" / "a.txt").read_text() == "x"
    assert not (local / "missing.txt").exists()


def test_pixel_chunking_presets_cover_every_pair_once():
    config = json.loads((WORKERS / "config.json").read_text(encoding="utf-8"))
    step1 = load_worker("1_worker_histogram_builder.py")
    seen = []
    for name, preset in config["pixel_chunking"].items():
        if not name.startswith("chunk_"):
            continue
        left = step1._parse_range(preset["pixels_left"])
        right = step1._parse_range(preset["pixels_right"])
        pairs = [(q, w) for q in left for w in right if w > q]
        assert preset["_pairs"] == len(pairs), name
        seen += pairs
    assert len(seen) == len(set(seen)) == 256 * 255 // 2


@pytest.mark.parametrize("script", SINGLE_JOB)
def test_single_job_scripts_exit_quietly_on_other_workers(script, tmp_path):
    # No config.json in the working directory: the script must exit 0
    # before it ever looks for one.
    env = dict(os.environ, WORKER_ID="1", NUM_WORKERS="4", PYTHONDONTWRITEBYTECODE="1")
    env.pop("LOCAL_OUTPUT_PATH", None)
    env.pop("GLOBAL_OUTPUT_PATH", None)
    result = subprocess.run(
        [sys.executable, str(WORKERS / script)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert not any(tmp_path.iterdir())
