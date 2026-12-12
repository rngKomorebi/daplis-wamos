# DAPLIS-WAMOS

LinoSPAD2 cluster analysis for the wamos master app: standalone worker scripts
that turn raw `.dat` files into pixel-pair coincidence histograms, fit them,
and collect the fits into sensor maps. The master app runs the scripts in
series and fans each step out over workers.

The scripts were ported from daplis-ca's `functions/cluster/workers`. Step 1
was rewritten for memory and speed, and step 2 and step 3 changed their file
formats, so they are not drop-in copies of the cluster versions; the
pre-optimisation wamos scripts in `archive/original/` are the reference the
live ones are checked against (see "Resource use"). The analysis itself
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
| `archive/original/` | the pre-optimisation scripts, for comparison; not shipped |

## Known issues

`CHANGELOG.md` lists the known issues that change results.

## The contract

Each script is **standalone**: one `.py` plus `config.json`, dropped into a
working directory, run with no arguments. Nothing is imported from a sibling
file, so a script can be shipped to a node on its own.

**Environment variables** (injected by the master app):

| Variable | Meaning |
| --- | --- |
| `WORKER_ID` | 0-based index of this worker |
| `NUM_WORKERS` | total workers for this step |
| `LOCAL_OUTPUT_PATH` | per-job folder the UI watches for telemetry |
| `GLOBAL_OUTPUT_PATH` | shared batch folder the next step reads |

**Working directory** holds the script and `config.json` — that is all the
execution directory is used for. Data lives under `base_dir`
(`/home/kulkoser` by default), not next to the script, so a worker resolves
the same paths wherever the master app happens to launch it. Every path is
rebuilt from `config.json` — nothing is hardcoded.

**Outputs are written three times**: the canonical copy stays in the data
folder (unchanged from the cluster layout), then it is copied to
`LOCAL_OUTPUT_PATH` and to `GLOBAL_OUTPUT_PATH`. Both are optional — with
neither set, a script behaves exactly like its cluster original.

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
path instead if you want to bypass it for one dataset. Note that `range_left` /
`range_right` appear in more than one section on purpose: in step 1 they are
the range the histogram is *built* over, in step 3 they are the *display*
window.

## Pipeline

Steps 1–3 are the usual run and keep their numbering.

| # | Script | Shape | Produces |
| --- | --- | --- | --- |
| 1 | `1_worker_histogram_builder.py` | parallel over .dat files | `histogram_data/<pix>/histograms_<id>.npy` |
| 2 | `2_worker_merger.py` | single job | `merged_histogram_data/histograms_merged_0.npy` (+ `.counts.npy`/`.index.npz`, see below) |
| 3 | `3_worker_fit_lmfit.py` | parallel over pixel pairs | `results/fits/lmfit/*.png`, `*_fit_summary.pkl` |
| 4 | `4_worker_combine.py` | single job | combined `final_histograms.npz` across datasets |
| 5 | `5_worker_collect_fits.py` | single job | `results/fits/lmfit_collected/fit_summary_all.pkl` + parameter maps / 2-D histograms |

### Rerunning failed step-1 workers

The counterpart of daplis-ca's `functions/cluster/find_missing_workers.sh` +
`functions/cluster/_1_rerun_failed_histogram_builder.sh`. Set
`step1_histogram_builder.skip_existing` to `true` and submit step 1 again
with the **same** `NUM_WORKERS` as the original run. The worker count decides
which `.dat` files each worker reads, so it must not change. A worker whose
`histograms_<id>.npy` already exists exits at once, so only the failed ones
are rebuilt. Run step 2 again afterwards, and set `skip_existing` back to
`false` before a run on new settings, or the old files would be kept.

Workers write `histograms_<id>.npy.part` and rename it when done, so a
killed job never leaves a file that looks finished. `fresh_run` and
`skip_existing` cannot both be true.

`_2_worker_final_merge.py` is the alternative to step 2: it writes
`final_histograms.npz` (2-D `counts` + `pair_labels`) instead of the per-pair
dict. Step 3 reads the step-2 dict; step 4 reads the NPZ, so run the final
merge before combining datasets.

`_3_worker_fit_combined.py` is the alternative to step 3: rather than one fit
per pair, it sums the delta-t columns named by `combine_pairs` into a single
histogram and fits that once, into
`results/fits/lmfit_combined/<output_tag>_{corrected.png,lmfit.png,fit_summary.pkl}`.
It is the histogram-domain equivalent of
`daplis.functions.fits.fit_with_gaussian_combine`, which pools the raw delta-t
arrays before fitting — every column shares one binning here, so summing the
columns is the same operation. Single job, and it reads the same step-2 dict
step 3 does, so the two are interchangeable after step 2.

`combine_pairs` accepts any of:

| Value | Meaning |
| --- | --- |
| `"all"` | every column in the file |
| `["51_151", "52,152"]` | these columns, either spelling |
| `[[51, 151], [52, 152]]` | same, as pairs |
| `{"left": "51-53", "right": "151-153"}` | the 3×3 cross product |

Columns that are empty, mis-binned, or absent are reported and skipped rather
than aborting the fit; the ones actually used are recorded in the summary
pickle under `combined.pairs`.

Two details worth knowing. The bin-efficiency correction runs per column
*before* summing — the profile comes from each column's own off-peak windows,
so it describes that pair's TDCs and must not be carried across pairs. And
`align_peaks` (default `false`) rolls each column onto `mu_guess` before
summing: leave it off to reproduce daplis, turn it on when the per-pair delays
are something you want removed rather than measured, since combining columns
with different centres widens the peak.

### Step 5 — collecting the fits

`5_worker_collect_fits.py` reads every per-pair `{pix1}_{pix2}_fit_summary.pkl`
from step 3 and writes one pickle:

```python
d = pickle.load(open("fit_summary_all.pkl", "rb"))
df = pd.DataFrame(d["params"])   # pix1, pix2, folder, C, C_err, mu, mu_err,
                                 # sigma, sigma_err, bckg, bckg_err, chi2red,
                                 # nfree, SNR — one row per pair
d["meta"]                        # n_pairs, n_failed, n_duplicates, source_dirs
```

Only the scalar fit parameters are kept, so the full sensor is well under
1 MB; the per-pair arrays stay in the step-3 files. Errors lmfit could not
estimate are NaN, and unreadable files are reported and skipped.

With `scope: "all"` (default) it reads every
`histogram_data/<pix>/merged_histogram_data/results/fits/lmfit` folder
(where step 3 writes), so the five
`pixel_chunking` runs end up in one file and one map, written to
`histogram_data/results/fits/lmfit_collected/`. A pair found in more than
one folder is taken from the newest file. `scope: "current"` reads only the
`pixels_left`×`pixels_right` folder and writes next to it.

Plots: `maps` lists parameters drawn as a pixel map (x = pix2, y = pix1,
colour = parameter), `hist2d` lists `[x, y]` parameter pairs drawn as 2-D
histograms. Nothing is filtered; `color_percentiles` (default 1–99) only
sets the colour scale and the hist2d axis span so a few runaway fits do not
wash out the plot — `[0, 100]` shows the full range.

## Sensor population

A separate two-step run, unrelated to the histogram pipeline:

| Script | Shape | Produces |
| --- | --- | --- |
| `worker_senpop_builder.py` | parallel over .dat files | `senpop_data/<id>_senpop_numbers.npy` |
| `worker_senpop_combiner.py` | single job | `senpop_data/senpop_combined.{png,pkl}` |

The combiner needs the builder's worker count to reproduce the per-worker
weights. It infers this from the files on disk; set `senpop.num_of_chunks` in
config.json to override.

Steps marked *single job* ignore `NUM_WORKERS` and exit quietly on any worker
other than 0, so they are safe to submit with the same fan-out as the rest.

## Resource use

The pre-optimisation scripts are kept in `archive/original/` for comparison; on
synthetic data both produce identical histograms and fit summaries.

- **Step 1** decodes each `.dat` file one TDC row at a time from the raw
  uint32 words (daplis' unpacker widened the whole file to int64 and
  transposed it, ~5× the file size), and bins deltas straight into the
  histogram (no per-pair delta arrays). The window is clipped to the
  histogram range, since deltas outside it were never counted. Peak memory
  is about 3× the file size plus the histograms, logged per file; the
  worker refuses to start if its estimate exceeds `mem_budget_gb`.
- **Histogram size** per worker is
  `pairs × (range_right − range_left) / 17.86 ps × 4 bytes`, written once
  per worker. Steps 3 and `fit_combined` only use ±20 ns, so a ±200 ns build
  costs 10× the memory, disk and merge time for the same fits. At ±20 ns
  the full 0-255×0-255 map (32,640 pairs) is ~290 MB per worker and fits
  one pass, instead of re-reading all the data once per pixel block.
- Per-worker files are int32; the merges sum in int64.
- **Step 2** also writes the merged counts as a 2-D, memory-mappable
  `histograms_merged_0.counts.npy` + `histograms_merged_0.index.npz`.
  Steps 3 and `fit_combined` use it when it is at least as new as the dict,
  so each fit worker reads only its own rows instead of the whole file.
- **Final merge** and **step 4** add one file / dataset at a time instead of
  holding all of them in memory.
- Steps 1, 3 and `fit_combined` pin `OMP_NUM_THREADS` & co. to 1 unless the
  environment sets them, so a 1-CPU job does not start a thread per core.

## Notes

Several scripts print `✓` and `—`. On a UTF-8 cluster that is fine; if the
master app captures stdout under a non-UTF-8 locale, set
`PYTHONIOENCODING=utf-8` in the job environment.
