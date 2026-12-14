# DAPLIS-WAMOS

LinoSPAD2 cluster analysis for the wamos master app: standalone worker scripts
that turn raw `.dat` files into pixel-pair coincidence histograms, fit them,
and collect the fits into sensor maps. The master app runs the scripts in
series and fans each step out over workers.

The scripts were ported from daplis-ca's `functions/cluster/workers`. Step 1
was rewritten for memory and speed, and step 2 and step 3 changed their file
formats, so they are not drop-in copies of the cluster versions. The
pre-optimisation wamos scripts are kept in `archive/original/` for reference;
nothing runs them or compares against them automatically. The analysis itself
builds on [daplis](https://github.com/rngKomorebi/daplis).

## Installation

```bash
git clone https://github.com/rngKomorebi/daplis-wamos.git
cd daplis-wamos
pip install -e ".[dev]"
```

The scripts need daplis, numba, numpy, lmfit and matplotlib (see
`pyproject.toml`). To hand a script to the master app, copy it and
`config.json` from `src/daplis_wamos/workers/`; from an installed package,

```python
from daplis_wamos import workers_dir
workers_dir()   # folder with the scripts and config.json
```

## Repository layout

| Path | What |
| --- | --- |
| `src/daplis_wamos/workers/` | the worker scripts and the shared `config.json` |
| `tests/` | pytest suite (`python -m pytest`) |
| `archive/original/` | the pre-optimisation scripts, for reference; not shipped |
| `scripts/` | interactive analysis scripts (e.g. `compare_dither.py`); not shipped |

## Known issues

`CHANGELOG.md` lists the known issues that change results.

## The contract

Each script is **standalone**: one `.py` plus `config.json`, dropped into a
working directory, run with no arguments. Nothing is imported from a sibling
file, so a script can be shipped to a node on its own. The helpers every
script needs are copied into each one; `tests/test_handshake.py` checks that
the copies stay identical.

**Environment variables** (injected by the master app):

| Variable | Meaning |
| --- | --- |
| `WORKER_ID` | 0-based index of this worker |
| `NUM_WORKERS` | total workers for this step |
| `LOCAL_OUTPUT_PATH` | per-job folder the UI watches for telemetry |
| `GLOBAL_OUTPUT_PATH` | batch folder that receives an export copy of each step's outputs; no step reads its input from there |

**Working directory** holds the script and `config.json` — that is all the
execution directory is used for. Data lives under `base_dir`, which every
config must set to an absolute path; a script never falls back to a default
folder. Data paths are rebuilt from `config.json`. What is fixed in the code:
the 17.86 ps bin width and the 2.5 ns window grid of the bin-efficiency
correction (−20 ns + k × 2.5 ns), and the `combined/` folder step 4 writes
under `base_dir`.

**Outputs are written three times**: the canonical copy stays in the data
folder, then it is copied to `LOCAL_OUTPUT_PATH` and to `GLOBAL_OUTPUT_PATH`.
Both are optional.

**Exit codes**: a step that cannot do its job (missing or incomplete input,
an unknown column, a failed combined fit) exits 1, so the master app sees the
failure. A single pair that cannot be fitted in step 3 is not a failure of
the step.

## config.json

One shared file, sectioned per step. A key is resolved in this order:

1. the step's own section (e.g. `step3_fit_lmfit`)
2. `common`
3. the top level

The top-level fallback means a flat config.json still works unchanged. Each
section carries a `_description` naming the script it drives.

Values shared by every step (`base_dir`, `data_folder`, pixel ranges, board
numbers, `timestamps`, `params_dir`) belong in `common`. `base_dir` is the
absolute root every data path hangs off; set `data_folder` to an absolute
path instead if you want to bypass it for one dataset. `params_dir` (masks and
calibration data) is read by step 1 and the senpop builder. Note that
`range_left` / `range_right` appear in more than one section on purpose: in
step 1 they are the range the histogram is *built* over, in step 3 they are
the *display* window.

Pixel selections are written `"0-26"`, `"0,5,26"` or `"0-3,7"`. The output
folder is named after the selection, `<left>x<right>`: a contiguous range
keeps the name it always had (`0-26x0-255`), any other selection gets one of
its own (`0,5,26x0-255`), so two selections never write into one folder.

## Pipeline

Steps 1–3 are the usual run and keep their numbering.

| # | Script | Shape | Produces |
| --- | --- | --- | --- |
| 1 | `1_worker_histogram_builder.py` | parallel over .dat files | `histogram_data/<pix>/histograms_<id>.npy` + `.meta.json` |
| 2 | `2_worker_merger.py` | single job | `merged_histogram_data/histograms_merged_0.npy` (+ `.counts.npy`/`.index.npz`, see below) |
| 3 | `3_worker_fit_lmfit.py` | parallel over pixel pairs | `results/fits/lmfit/*_fit_summary.pkl` (+ PNGs) |
| 4 | `4_worker_combine.py` | single job | combined `final_histograms.npz` across datasets |
| 5 | `5_worker_collect_fits.py` | single job | `results/fits/lmfit_collected/fit_summary_all.pkl` + parameter maps / 2-D histograms |

### The bin-efficiency correction and the fit

The random-coincidence background of a pair is flat apart from a pattern that
repeats every 2.5 ns (one TDC period: the fine bins are not all the same
width). With `correct_histogram: true` (the default) step 3 measures that
pattern on the 2.5 ns windows of the grid −20 ns + k × 2.5 ns that lie whole
inside the histogram and clear of the peak region,
`mu_guess ± (mu_window + 3 sigma_max)`, and divides every bin by the pattern
at its own phase on that grid, so a build range off the grid is corrected in
phase. The pattern is built from sums over the windows, not from ratios of
single bins, so empty bins do not bias it. Below 10 off-peak counts per phase
bin it would be mostly noise, and the correction is skipped for that pair;
the summary's `correction` says what was done.

The fit is a Gaussian on a flat background (lmfit, bounded parameters). Its
weights come from the fitted model, not from the observed counts, which pulled
the background down at low counts (0.78 of the truth at 5 counts per bin).
Every pair attempted gets a summary: `status` is `"ok"`, or why it could not
be fitted (its parameters are then NaN). The parameters include `success` and
`nfev` (a fit that hit the evaluation limit), and `C_at_bound`,
`mu_at_bound`, `sigma_at_bound`: a fit with no real peak tends to put sigma on
a bound. `SNR` is the peak height over the Poisson noise of the background in
raw counts per bin, whatever `normalize` and `coarse_factor` are.

### Dither

The calibration gives every fine code of a pixel one time, the right edge of
the code's interval; the intervals are unequal (0 to ~90 ps for daplis' B7d
#28 calibration). Binned on the uniform 17.86 ps grid, those discrete times
make a pattern that repeats every 2.5 ns, even with a perfect calibration.
`"dither": true` in `common` (off by default) gives every photon a time drawn
uniformly inside its code's interval instead, where a random photon could
have arrived; that pattern goes away and what remains of the 2.5 ns
structure is calibration error. The draws are seeded by file, pixel and
`dither_seed`, so a rerun or another split over workers gives the same counts.

A dithered run writes to `histogram_data/<pixels>_dither`; steps 2-5 read
`dither` from `common` and follow it, and step 5 collects plain and dithered
folders separately. Dither and `correct_histogram` are independent, so both
runs can be fitted with and without the correction.
`scripts/compare_dither.py` does that for the pairs with the most counts and
plots the comb left in each.

### Step-1 runs and the merge

Every step-1 worker writes `histograms_<id>.npy` and then
`histograms_<id>.meta.json`: the run's signature (a hash of the `.dat` file
list and of every setting that changes the counts), the worker id and count,
and the size of the finished `.npy`. Step 2 and the final merge merge the
**newest run only**, and only when every one of its workers is present and
whole; they stop with an error otherwise. Files of other runs in the same
folder (an earlier run with more workers, or other settings) are listed and
left out, never summed in. A `.npy` without its meta file, as an older step 1
wrote them, is left out too: rerun step 1 for such a folder.

Workers write to `.part` files and rename them when done, so a killed job
never leaves a file that looks finished.

### Rerunning failed step-1 workers

The counterpart of daplis-ca's `functions/cluster/find_missing_workers.sh` +
`functions/cluster/_1_rerun_failed_histogram_builder.sh`. Set
`step1_histogram_builder.skip_existing` to `true` and submit step 1 again
with the **same** `NUM_WORKERS` and settings as the original run. A worker
whose output of that same run exists exits at once, so only the failed ones
are rebuilt; with other settings nothing is skipped. Then run step 2 again.

`fresh_run: true` rebuilds every chunk and also deletes the files of other
runs in the folder. `fresh_run` and `skip_existing` cannot both be true.

### Other ways through

`_2_worker_final_merge.py` is the alternative to step 2: the same worker files
and checks, written as `final_histograms.npz` (2-D `counts` + `pair_labels`).
Step 4 combines these across datasets. Step 3 and `fit_combined` read step 2's
dict when it exists and a `final_histograms.npz` otherwise, so they can also
fit the output of the final merge or of step 4 (set `data_folder` to
`combined/<combined_name>` for the latter).

`_3_worker_fit_combined.py` is the alternative to step 3: rather than one fit
per pair, it sums the delta-t columns named by `combine_pairs` into a single
histogram and fits that once, into
`results/fits/lmfit_combined/<output_tag>_{fit_summary.pkl,corrected.png,lmfit.png}`.
It follows the idea of `daplis.functions.fits.fit_with_gaussian_combine`,
which pools the raw delta-t arrays before fitting: every column shares one
binning, so summing the columns pools the same events. It is not the same fit:
daplis bins the pooled deltas itself, applies no bin-efficiency correction and
fits without weights, while this script keeps step 1's bins and fits like
step 3. Single job.

`combine_pairs` accepts any of:

| Value | Meaning |
| --- | --- |
| `"all"` | every column in the file |
| `["51_151", "52,152"]` | these columns, either spelling |
| `[[51, 151], [52, 152]]` | same, as pairs |
| `{"left": "51-53", "right": "151-153"}` | the 3×3 cross product |

Columns that are empty, mis-binned, or absent are reported and skipped rather
than aborting the fit; the ones actually used are recorded in the summary
pickle under `combined.pairs`. With `rewrite: false` an earlier fit is kept
only if it was made from the same `combine_pairs`.

Two details worth knowing. The bin-efficiency correction is applied to the
summed histogram, from its own off-peak windows: a single pair rarely has the
counts for a profile that is not mostly noise. And `align_peaks` (default
`false`) moves each column so its peak sits on `mu_guess` before summing, each
column corrected on its own first; only a peak that stands 5 σ above the
column's noise counts, and columns without one are summed where they are
(listed under `combined.not_aligned`). Leave it off to reproduce daplis.

### Step 5 — collecting the fits

`5_worker_collect_fits.py` reads every per-pair `{pix1}_{pix2}_fit_summary.pkl`
from step 3 and writes one pickle:

```python
d = pickle.load(open("fit_summary_all.pkl", "rb"))
df = pd.DataFrame(d["params"])   # pix1, pix2, folder, C, C_err, mu, mu_err,
                                 # sigma, sigma_err, bckg, bckg_err, chi2red,
                                 # nfree, SNR — one row per pair
d["meta"]                        # n_pairs, n_not_fitted, n_failed,
                                 # n_duplicates, source_dirs
```

Only the scalar fit parameters are kept (about 5 MB for the full sensor); the
per-pair arrays stay in the step-3 files. `status` is `"ok"` or why the pair
could not be fitted, and `n_not_fitted` counts the latter. Errors lmfit could
not estimate are NaN, and unreadable files are reported and skipped. Step 3 deletes a pair's
old outputs before it refits it, so step 5 never collects a fit of data that
has since changed.

With `scope: "all"` (default) it reads every
`histogram_data/<pix>/merged_histogram_data/results/fits/lmfit` folder
(where step 3 writes), so the five
`pixel_chunking` runs end up in one file and one map, written to
`histogram_data/results/fits/lmfit_collected/`. A pair found in more than
one folder is taken from the newest file. `scope: "current"` reads only the
`pixels_left`×`pixels_right` folder and writes next to it.

Plots: `maps` lists parameters drawn as a pixel map (x = pix2, y = pix1,
colour = parameter), `hist2d` lists `[x, y]` parameter pairs drawn as 2-D
histograms. The plots show fitted pairs only; `min_abs_snr` > 0 also
leaves out pairs with a smaller |SNR| or with sigma at a bound (fits with no
real peak). The table keeps every pair; `color_percentiles` (default 1–99)
sets the colour scale and the hist2d axis span so a few runaway fits do not
wash out the plot, and a hist2d title says how many points fall outside that
span. `[0, 100]` shows the full range.

## Sensor population

A separate two-step run, unrelated to the histogram pipeline:

| Script | Shape | Produces |
| --- | --- | --- |
| `worker_senpop_builder.py` | parallel over .dat files | `senpop_data/<id>_senpop_numbers.npy` |
| `worker_senpop_combiner.py` | single job | `senpop_data/senpop_combined.png`, `senpop_combined_fig.pkl`, `senpop_combined_data.pkl` |

The builder counts every pixel's valid timestamps (with the step-1 mask from
`params_dir`) and records how many cycles it read and the largest timestamp
it saw. The combiner takes the newest builder run, needs every one of its
workers, and computes each pixel's rate from the sums over the whole run:
counts ÷ (cycles × acquisition window). Files with no valid timestamp, or not
one whole cycle, are reported and add no cycles. daplis is not used for the
rates: every released version takes the number of cycles from a chunk's last
file, and 1.4.0 the window too, which gave negative rates on the cluster.

Steps marked *single job* ignore `NUM_WORKERS` and exit quietly on any worker
other than 0, so they are safe to submit with the same fan-out as the rest.

## Resource use

- **Step 1** decodes each `.dat` file one TDC row at a time from the raw
  uint32 words (daplis' unpacker widened the whole file to int64 and
  transposed it, ~5× the file size), and bins deltas straight into the
  histogram (no per-pair delta arrays). The window is clipped to the
  histogram range, since deltas outside it were never counted, and cycles
  are laid out with a gap of two windows, so no pair spans two cycles. Peak
  memory is about 3× the file size plus twice the histograms, logged per
  file; the worker refuses to start if its estimate exceeds `mem_budget_gb`.
- **Histogram size** per worker is
  `pairs × (range_right − range_left) / 17.86 ps × 4 bytes`, written once
  per worker. Steps 3 and `fit_combined` only use ±20 ns, so a ±200 ns build
  costs 10× the memory, disk and merge time for the same fits. At ±20 ns
  the full 0-255×0-255 map (32,640 pairs) is ~290 MB per worker and fits
  one pass, instead of re-reading all the data once per pixel block.
- Per-worker files are int32; the merges sum in int64.
- **Step 2** also writes the merged counts as a 2-D, memory-mappable
  `histograms_merged_0.counts.npy` + `histograms_merged_0.index.npz`. The
  index is written last and names the counts file it belongs to; steps 3 and
  `fit_combined` use the pair only when it matches, so each fit worker reads
  only its own rows instead of the whole file.
- **Step 3** spends most of its time drawing the two PNGs per pair;
  `save_plots: false` writes the fit summaries only.
- **Final merge** and **step 4** add one file / dataset at a time instead of
  holding all of them in memory.
- Steps 1, 3 and `fit_combined` pin `OMP_NUM_THREADS` & co. to 1 unless the
  environment sets them, so a 1-CPU job does not start a thread per core.

## Notes

The scripts print a few non-ASCII characters (`±`, `—`). Each script sets its
output to replace what the job's encoding cannot show, so a non-UTF-8 log
never stops a run.
