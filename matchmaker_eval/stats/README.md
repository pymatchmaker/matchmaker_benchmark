# Statistics

Scripts to compare the score followers and build the tables for the paper.
Run them from the repository root, in the benchmark environment.

## Significance tests

```bash
python matchmaker_eval/stats/compare_methods.py
```

This downloads the latest released results and runs the tests. To use results you already have, give the folders:

```bash
python matchmaker_eval/stats/compare_methods.py FOLDER1 FOLDER2
```

The beyond-piano results are not in release v0.1.0. To download them, set `GITHUB_TOKEN`, or skip them with `--piano-only`.

For each dataset, and separately for audio and MIDI:

| | All methods | Pairs of methods |
| --- | --- | --- |
| Was the piece tracked? | Cochran's Q | McNemar |
| Mean beat error per piece | Friedman | Wilcoxon signed-rank |

Pairs are only tested if the test over all methods is significant. Their p-values are Holm-corrected.
Friedman uses the pieces that every method tracked, and Wilcoxon the pieces that both methods tracked.

## Offline alignment and perturbations

```bash
python matchmaker_eval/stats/compare_offline.py --offline OFFLINE_DIR FOLDER1 FOLDER2
```

```bash
python matchmaker_eval/stats/compare_diagnostics.py DIAG_DIR1 DIAG_DIR2
```

If two diagnostics folders have the same condition, the second one is used.

## Tables

```bash
python matchmaker_eval/stats/make_tables.py FOLDER1 FOLDER2 --offline OFFLINE_DIR --diagnostics DIAG_DIR1 DIAG_DIR2
```

This writes the LaTeX tables, `summary.md` and a preview to `matchmaker_eval/stats/results/tables/`. The PDF preview needs `latexmk`.

Some columns are computed from the `wp_*.tsv` and `gt_*.tsv` files of each run. CI artifacts have them, the release does not. Without them, those cells show `--`.
