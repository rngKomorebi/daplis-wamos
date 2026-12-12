# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).


## [Unreleased]

### Added

- The wamos worker scripts, moved out of daplis-ca
  (`src/daplis_ca/functions/wamos/`, where they were never tracked in git)
  into a repository of their own, laid out like daplis:
  - the nine live scripts and `config.json` in `src/daplis_wamos/workers/`,
    unchanged apart from line endings (CRLF to LF, so `./script.py` works on
    the Linux nodes);
  - the pre-optimisation scripts in `archive/original/`, for comparison.
- `pyproject.toml` (version from git tags with setuptools_scm, as in daplis),
  `.gitattributes` keeping text files LF, pre-commit, and a CI workflow:
  ruff, pytest on Linux and Windows for Python 3.9-3.12, and pytest against
  the built wheel.
- Tests that pin the current behaviour before any fix:
  - step 1 gives bin-for-bin the counts of a brute-force reference on
    synthetic data;
  - every copy of the shared handshake helpers is identical across the
    scripts;
  - `config.json` parses, keys resolve section > `common` > top level, and the
    five `pixel_chunking` presets cover every pair exactly once;
  - the single-job scripts exit 0 at once on any worker but 0.

### Known issues

Found by a code audit (the reports are kept outside the repository). The ones
that change results:

- Step 2 sums every `histograms_*.npy` in the folder, so files from an earlier
  run with more workers are counted again (D1), and an unreadable worker file
  is skipped with a warning (D2).
- The bin-efficiency correction in step 3 and fit_combined counts part of a
  peak at or just below `mu_guess = 0` as background (D8), erases low-count
  histograms (D7), and is applied with the wrong phase when the step-1 range
  is not on the 2.5 ns grid (D9).
- Below about 20 counts per bin the fit weights bias the background low and
  the contrast high (D10).
