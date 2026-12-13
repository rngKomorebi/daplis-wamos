"""Shared helpers: load a worker script by path, write synthetic .dat files."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from daplis_wamos import workers_dir

WORKERS = workers_dir()

LIVE_SCRIPTS = sorted(p.name for p in WORKERS.glob("*.py") if p.name != "__init__.py")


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


def write_dat(
    path: Path,
    rng: np.random.Generator,
    cycles: int,
    timestamps: int,
    cycle_codes: int = 20000,
    pair=(5, 30),
    delay_codes: int = 56,
):
    """Write a 2212b-layout .dat file with a coincidence peak between `pair`.

    Every cycle holds 65 TDC rows of `timestamps` uint32 words: bit 31 valid,
    bits 29:28 the pixel in the TDC, bits 27:0 the TDC code. A short cycle
    (`cycle_codes`) gives plenty of random coincidences in a +-25 ns window.
    """
    words = np.zeros((cycles, 65, timestamps), dtype=np.uint32)
    q, w = pair
    for c in range(cycles):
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
        for tdc, pixel, cc in (
            (q // 4, q % 4, q_codes),
            (w // 4, w % 4, q_codes + delay_codes + rng.integers(-3, 4, k)),
        ):
            row = words[c, tdc]
            valid = row[row >= 0x80000000]
            extra = (
                (np.uint32(1) << np.uint32(31))
                | (np.uint32(pixel) << np.uint32(28))
                | cc.astype(np.uint32)
            )
            merged = np.concatenate([valid, extra])[:timestamps]
            merged = merged[np.argsort(merged & 0xFFFFFFF, kind="stable")]
            row[:] = 0
            row[: merged.size] = merged
    words.tofile(path)


@pytest.fixture
def rng():
    return np.random.default_rng(12345)
