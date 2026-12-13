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
    "_load_config",
    "_cfg",
    "_parse_range",
    "_to_bool",
    "_pixel_dirname",
    "_data_root",
    "_histogram_dir",
    "_route_outputs",
    "_platform_env",
]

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
    found = {h: {} for h in HELPERS}
    for script in LIVE_SCRIPTS:
        tree = ast.parse((WORKERS / script).read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name in found:
                if (
                    node.body
                    and isinstance(node.body[0], ast.Expr)
                    and isinstance(getattr(node.body[0], "value", None), ast.Constant)
                ):
                    node.body = node.body[1:]  # docstrings may differ
                found[node.name][script] = ast.dump(node)
    return found


# Known, harmless divergence: fit_combined's _parse_range also accepts None.
ALLOWED_VARIANTS = {("_parse_range", "_3_worker_fit_combined.py")}


@pytest.mark.parametrize("helper", HELPERS)
def test_helper_copies_are_identical(helper):
    copies = _helper_sources()[helper]
    assert copies, f"{helper} is defined nowhere"
    reference = max(set(copies.values()), key=list(copies.values()).count)
    differing = sorted(
        s
        for s, src in copies.items()
        if src != reference and (helper, s) not in ALLOWED_VARIANTS
    )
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


@pytest.mark.parametrize(
    "value, expected",
    [
        ("0-3", [0, 1, 2, 3]),
        ("22,23,24", [22, 23, 24]),
        ([5, "6"], [5, 6]),
    ],
)
def test_parse_range(value, expected):
    step1 = load_worker("1_worker_histogram_builder.py")
    assert step1._parse_range(value) == expected


def test_pixel_chunking_presets_cover_every_pair_once():
    config = json.loads((WORKERS / "config.json").read_text(encoding="utf-8"))
    step1 = load_worker("1_worker_histogram_builder.py")
    seen = []
    for name, preset in config["pixel_chunking"].items():
        if not name.startswith("chunk_"):
            continue
        left = step1._parse_range(preset["pixels_left"])
        right = step1._parse_range(preset["pixels_right"])
        seen += [(q, w) for q in left for w in right if w > q]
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
