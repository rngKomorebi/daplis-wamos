# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

Letters and numbers in brackets (D1, T5, …) are the finding ids of the code
audit of 2026-12-12; the audit report itself is kept outside the repository.


## [0.2.0] - 2026-12-14

### Added

- **Dither** in step 1 (`"dither": true` in `common`, off by default). The
  TDC calibration gives each fine code one time, the right edge of its
  interval, so calibrated times form a discrete comb; binned on the uniform
  17.86 ps grid it makes a 2.5 ns pattern in the delta-t histograms even
  with a perfect calibration. With dither every photon gets a time drawn
  uniformly inside its code's interval instead. On daplis' bundled
  calibration (B7d #28) and photons with uniform arrival times, the 2.5 ns
  folded histogram goes from chi2/dof 24 (49 % peak to peak) to 0.9. The
  draws are seeded by file, pixel and `dither_seed`, so reruns and any split
  over workers give the same counts. A dithered run writes to
  `<pixels>_dither`, and steps 2-5 follow it there; step 5 collects plain
  and dithered folders separately. It is independent of
  `correct_histogram`, so all four combinations can be compared.
- `scripts/compare_dither.py`: fits the pairs with the most counts four
  ways (plain or dithered, with or without the correction) from the two
  merged files, and plots how much 2.5 ns comb is left and how the fits
  compare.


## [0.1.0] - 2026-12-14

### Fixed

- **The bin-efficiency correction** (D7, D8, D9, D29). The pattern is built
  from sums over the off-peak 2.5 ns windows instead of averaging
  median / count ratios, so empty bins no longer erase a histogram; it is
  skipped below 10 counts per phase bin. Every window that overlaps
  `mu_guess ± (mu_window + 3 sigma_max)` is left out, so the peak no longer
  leaks into it (noise-free: 3.00 % fitted as 2.81 %, now 3.000 %). It is
  applied by phase on the −20 ns + k × 2.5 ns grid, so a build range off the
  grid is corrected correctly (±21 ns: 5.41 % and χ²_red 18, now 3.000 %).
  fit_combined corrects the summed histogram instead of every column, and
  its `total_counts` is the raw sum.
- **The fit** (D10, D26, D12, D13, D14, D28). Weights come from the fitted
  model (one Neyman pass, then two model-weighted ones): at 5 counts per bin
  the background is unbiased (0.78 of the truth before). The contrast bound
  uses the mean when the median bin is empty, so sparse pairs are fitted.
  Every pair attempted gets a summary with a `status`; step 5 counts the
  unfitted ones and plots only fitted pairs (`min_abs_snr` also leaves out
  weak peaks and sigma at a bound). SNR no longer depends on `normalize`; a
  non-positive background gives NaN contrast; `success`, `nfev` and
  `*_at_bound` flags are stored.
- **`align_peaks`** (D11) moves a column only when its peak stands 5 σ above
  the column's noise; noise columns are summed where they are.
- **Sensor population rates** (D31, D23). The builder now counts each pixel's
  valid timestamps itself and records the cycles it read and the largest
  timestamp it saw; the combiner computes rate = Σ counts ÷ (Σ cycles ×
  window) over the whole run. The rates no longer depend on the daplis
  version: daplis 1.4.0 gave negative rates when a chunk's last file held no
  valid timestamp, and every released daplis mis-scaled a chunk whose last
  file was short. Files with no valid timestamp or no whole cycle are
  reported and add no cycles. The combiner takes the newest builder run only,
  fails when one of its workers is missing, and ignores stray file names.
  **Rerun senpop**: `*_senpop_numbers.npy` files of the old format are
  refused.
- **Merging only one step-1 run** (D1, D2, D5, D25). Step 1 writes a
  `histograms_<id>.meta.json` next to each `.npy`; step 2 and the final merge
  take the newest run only, need every one of its workers whole, stop on a
  file that does not load, and refuse workers with different bin edges.
  Files of other runs are listed and left out instead of being summed in.
  `skip_existing` skips only the output of the same run; `fresh_run` also
  deletes the files of other runs. A pixel selection that is not a
  contiguous range gets a folder of its own (`0,26x0-255`) instead of sharing
  `0-26x0-255`. **Rerun step 1** for existing folders: files without a meta
  file are not merged.
- **Step 2's side files** (D3) are written under temporary names, the index
  last; the index records which counts file it describes, and steps 3 and
  fit_combined use the side files only when they match.
- **Stale fit outputs** (D4): step 3 deletes a pair's old summary and PNGs
  before it refits it, or when the pair is now empty.
- **Step 4's output can be fitted** (D6): step 3 and fit_combined read a
  `final_histograms.npz` when there is no step-2 dict.
- **Step 1 reading raw files** (D15, D17, D18, D19, D20): a file that ends
  in part of a cycle is read up to its last whole cycle; files with the
  absolute-timestamp header are recognised (or set `absolute_timestamps`);
  the cycle length is taken per file, so an empty first file no longer gives
  a negative one; cycles are laid out with a gap of two windows, so no pair
  spans two cycles (this removes a few cross-cycle coincidences from the
  counts); the mask file is opened by its exact name; a selection that gives
  no pairs is an error; the memory estimate counts the copy made on saving.
  Step 1 stops when it finds no `.dat` file.
- **Exit codes** (D21, D22): steps 2 and 3 and fit_combined exit 1 when they
  cannot do their job, and step 3 no longer crashes when
  `LOCAL_OUTPUT_PATH` does not exist yet.
- **Robustness** (D24, D27, D30): a relative `base_dir` is refused; step 4
  refuses datasets with different binning or listed twice; fit_combined
  accepts a single pixel in `{"left": …, "right": …}` and refits when
  `combine_pairs` changed; merged outputs are written atomically; the
  step-5 2-D histograms say how many points fall outside their axis span;
  output that the job's encoding cannot show is replaced instead of
  stopping the run.

### Changed

- `base_dir` and `params_dir` are required; nothing falls back to
  `/home/kulkoser` (S2).
- Step 3 and fit_combined draw the histogram with `ax.stairs` instead of
  ~2,800 bar patches (2.7× faster per pair), and `save_plots: false` skips
  the PNGs (P1).
- `config.json`: step 1 builds ±20 ns, the range the fits use (P3); the
  `pixel_chunking` presets carry their `_pairs` counts (W5); code defaults
  match the config (W8).
- Step 4 reads array shapes from the `.npz` headers instead of decompressing
  the counts three times (P2).
- The workers' ruff exemptions shrank to docstrings, import order and
  mid-file imports (H8); `numpy>=1.23`, which `matplotlib>=3.9` needs (H11).
- The scripts are executable (W13).

### Added

- Tests (T2–T12): step 1 against a reference built from daplis' own
  unpacker and calibration, within cycles, on both layouts, with unsorted
  rows, several workers, part cycles, the absolute-timestamp header and
  empty files; the merge with stale, missing, truncated, unreadable and
  mis-binned worker files; the side files; the whole pipeline run as the
  master app runs it, including the error exits; the senpop cases above;
  behaviour tests of the shared helpers.
- CI builds the sdist and runs the tests against it.
- `.git-blame-ignore-revs` with the black reformatting commit.

### Known issues

- Fits of weak peaks (contrast within a few times its error) are poorly
  determined: sigma often sits on a bound and C trades off against it, which
  biases the mean C of such fits a little low (synthetic, 200 counts per
  bin, true 5 %: 3.9 % with these weights and with the old ones). The
  `*_at_bound` flags and `min_abs_snr` mark them.
- The correction assumes the background pattern repeats every 2.5 ns;
  structure that does not (cross-talk or afterpulsing near 0 ps, dead time
  of pixels on one TDC) is not removed and goes into the fitted background
  or peak.


## [0.1.0] - 2026-12-14

### Added

- The wamos worker scripts, moved out of daplis-ca
  (`src/daplis_ca/functions/wamos/`, where they were never tracked in git)
  into a repository of their own, laid out like daplis:
  - the nine live scripts and `config.json` in `src/daplis_wamos/workers/`,
    unchanged apart from line endings (CRLF to LF);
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

The ones that change results: step 2 sums every `histograms_*.npy` in the
folder, including those of earlier runs (D1), and skips an unreadable one
(D2); the bin-efficiency correction misbehaves (D7, D8, D9); the fit weights
bias low counts (D10); the senpop rates are wrong (D31). All but the
correction and fit issues are fixed in the next release.
