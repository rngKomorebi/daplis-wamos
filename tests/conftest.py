"""Shared helpers: load or run a worker script, write synthetic .dat files."""

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from daplis_wamos import workers_dir

WORKERS = workers_dir()

LIVE_SCRIPTS = sorted(p.name for p in WORKERS.glob("*.py") if p.name != "__init__.py")

DB, MB, FW = "B7d", "#28", "2212b"


def load_worker(script: str):
    """Import a worker script (its file name starts with a digit) as a module."""
    path = WORKERS / script
    name = "wamos_" + path.stem.lstrip("_0123456789")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def daplis_params_dir() -> Path:
    """Masks and calibration data shipped with daplis (calibration_data/, masks/)."""
    import daplis

    return Path(daplis.__file__).resolve().parent / "params"


def pixel_position(pixel: int, firmware: str = FW):
    """(tdc, position in the tdc) of a pixel, as daplis lays them out."""
    if firmware == "2212b":
        return pixel // 4, pixel % 4
    return pixel % 64, pixel // 64  # 2212s


def write_dat(
    path: Path,
    rng: np.random.Generator,
    cycles: int,
    timestamps: int,
    cycle_codes: int = 20000,
    pair=(5, 30),
    delay_codes: int = 56,
    firmware: str = FW,
    shuffle: bool = False,
    valid: bool = True,
    header: bool = False,
    extra_words: int = 0,
):
    """Write a .dat file with a coincidence peak between `pair`.

    Every cycle holds 65 TDC rows of `timestamps` uint32 words: bit 31 valid,
    bits 29:28 the pixel in the TDC, bits 27:0 the TDC code. A short cycle
    (`cycle_codes`) gives plenty of random coincidences in a +-25 ns window.
    shuffle: codes in a row out of time order (step 1 must sort them);
    valid=False: no valid word at all; header: two absolute-timestamp words
    before every cycle; extra_words: a part cycle at the end of the file.
    """
    words = np.zeros((cycles, 65, timestamps), dtype=np.uint32)
    q, w = pair
    for c in range(cycles):
        if not valid:
            break
        for tdc in range(64):
            n = int(rng.integers(timestamps // 2, timestamps + 1))
            codes = np.sort(rng.integers(0, cycle_codes, n)).astype(np.uint32)
            pix = rng.integers(0, 4, n).astype(np.uint32)
            words[c, tdc, :n] = (
                (np.uint32(1) << np.uint32(31)) | (pix << np.uint32(28)) | codes
            )
        # Correlated hits: copy pixel q's first codes into pixel w, + delay
        k = 5
        q_codes = rng.integers(0, cycle_codes - delay_codes - 4, k)
        for pixel, cc in (
            (q, q_codes),
            (w, q_codes + delay_codes + rng.integers(-3, 4, k)),
        ):
            tdc, pos = pixel_position(pixel, firmware)
            row = words[c, tdc]
            kept = row[row >= 0x80000000]
            extra = (
                (np.uint32(1) << np.uint32(31))
                | (np.uint32(pos) << np.uint32(28))
                | cc.astype(np.uint32)
            )
            merged = np.concatenate([kept, extra])[:timestamps]
            merged = merged[np.argsort(merged & 0xFFFFFFF, kind="stable")]
            row[:] = 0
            row[: merged.size] = merged
    if shuffle and valid:
        for c in range(cycles):
            for tdc in range(64):
                row = words[c, tdc]
                n = int(np.sum(row >= 0x80000000))
                row[:n] = rng.permutation(row[:n])
    out = words.reshape(cycles, -1)
    if header:
        stamps = np.arange(cycles, dtype=np.uint32)[:, None] * np.uint32(1000)
        out = np.hstack([stamps, np.zeros((cycles, 1), np.uint32), out])
    out = out.ravel()
    if extra_words:
        out = np.concatenate([out, np.full(extra_words, 0x80000001, np.uint32)])
    out.tofile(path)


def write_config(directory: Path, base_dir: Path, **sections) -> dict:
    """Write config.json for the scripts: common settings plus `sections`."""
    config = {
        "common": {
            "base_dir": str(base_dir),
            "data_folder": "data",
            "pixels_left": "0-7",
            "pixels_right": "0-39",
            "daughterboard_number": DB,
            "motherboard_number": MB,
            "firmware_version": FW,
            "timestamps": 50,
            "params_dir": str(daplis_params_dir()),
        }
    }
    for name, values in sections.items():
        if name == "common":
            config["common"].update(values)
        else:
            config[name] = values
    (Path(directory) / "config.json").write_text(json.dumps(config), encoding="utf-8")
    return config


def run_script(script: str, cwd: Path, worker_id=0, num_workers=1, **env_extra):
    """Run a worker script the way the master app does; return the result."""
    env = dict(
        os.environ,
        WORKER_ID=str(worker_id),
        NUM_WORKERS=str(num_workers),
        PYTHONDONTWRITEBYTECODE="1",
        MPLBACKEND="Agg",
    )
    env.pop("LOCAL_OUTPUT_PATH", None)
    env.pop("GLOBAL_OUTPUT_PATH", None)
    env.update({k: str(v) for k, v in env_extra.items()})
    return subprocess.run(
        [sys.executable, str(WORKERS / script)],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )


@pytest.fixture
def rng():
    return np.random.default_rng(12345)
