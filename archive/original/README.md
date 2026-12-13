> **Note (daplis-wamos):** this is the README of the pre-optimisation
> scripts, kept as it was. Two of its statements do not hold for the scripts
> in this folder: only `_3_worker_fit_combined.py` exits early on workers
> other than 0 (the other "single job" scripts do the whole job on every
> worker), and `GLOBAL_OUTPUT_PATH` is not read by any step. The live
> scripts and their documentation are in `src/daplis_wamos/workers/` and the
> top-level README.

# wamos — master-app port of the daplis-ca cluster functions

Same analysis as `functions/cluster/workers`, repackaged for the master app
that executes scripts in series. The analysis bodies are copied verbatim from
that folder — only the entry point differs. The PBS/`qsub` shell launchers in
`functions/cluster` have no counterpart here: the master app schedules the
workers instead.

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
| 2 | `2_worker_merger.py` | single job | `merged_histogram_data/histograms_merged_0.npy` |
| 3 | `3_worker_fit_lmfit.py` | parallel over pixel pairs | `results/fits/lmfit/*.png`, `*_fit_summary.pkl` |
| 4 | `4_worker_combine.py` | single job | combined `final_histograms.npz` across datasets |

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

## Notes

Several scripts print `✓` and `—`. On a UTF-8 cluster that is fine; if the
master app captures stdout under a non-UTF-8 locale, set
`PYTHONIOENCODING=utf-8` in the job environment.
