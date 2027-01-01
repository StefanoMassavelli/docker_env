# results/: dated runs, tables and figures (layout of 2026-12-17)

*Written 2026-12-18 on branch `reorg-v43`. The layout is applied once, after the 2026-12-17 campaign, by
`scripts/oneoff/reorganize_20261217.py --apply` (started by `archive/scripts/after_campaign_20261217.sh`); the planned moves are in
`scripts/oneoff/reorganize_20261217_dryrun.txt`. This file stays in place during the move
(`scripts/oneoff/reorganize_20261217.py:265`); the old `r_evals/README.md` is then kept as
`archive/markers/r_evals/README.md` (same script, line 333).*

## The three roots
Every result of the project is in one of three places (`dycon/paths.py:23`, user 2026-12-17):

| Root | What goes there |
|---|---|
| `results/<YYYY-MM-DD>_<label>/` | a campaign or an analysis of that day: 12-seed runs (`+` tags), their tables, evaluations, reports |
| `ablations/<method>/<ablation>/` | one ablation arm. `<method>`: `v4`, `v4.2`, `v4.3`, `A-QMIX`, `COPA`; `_reference` = the 6-seed base run of the method, `_tables` = tables shared by several arms |
| `archive/{v5,mag,pre-v4}/` | archived methods and records: DyCon v5 and v4.2 latent, Mag1-3, the runs before v4 (only their numbers are committed) |
| `archive/scripts/` | finished campaign scripts, moved there 2027-01-01; not to be started again |

Also in `archive/`: `MOVES.tsv` (`old<TAB>new|DELETED<TAB>bytes`, one line per moved or deleted item), `markers/<old
root>/` (old marker files) and `.reorg_20261217_done` (written last, when the move completed).

## Date folders
- **Name:** `<YYYY-MM-DD>_<label>`, e.g. `2026-12-16_v42-seeds12`, `2026-12-13_final_compare`. The date is the day the
  content was finished; for a `+` run (12 seeds) it is the day of its last S5 final evaluation (later S3 / S4 / invader
  re-evaluations do not move it) (`scripts/oneoff/reorganize_20261217.py:14`).
- **New runs** go to `results/<today>_<label>/data/<TAG>/` (`dycon.paths.results_root`, `dycon/paths.py:51-58`;
  `<label>`: `dycon`, `v4`, `v4.2`, `v4.3`), unless `$DYCON_RESULTS_ROOT` names another data folder. A chain sets it
  for all its steps: `scripts/chain_arm.sh` exports its RESULTS_ROOT argument (e.g. `ablations/v4.2/noGRU/data`).
- **After the move** the date folders are (from the dry run): `2026-12-01_important_runs`, `2026-12-03_evals`,
  `2026-12-04_figures`, `2026-12-04_seeds12`, `2026-12-06_seeds12`, `2026-12-08_seeds12-modeB`,
  `2026-12-10_plan_homogeneity`, `2026-12-10_plan_knockout`, `2026-12-10_strategy_matrix`, `2026-12-13_final_compare`,
  `2026-12-14_ram`, `2026-12-16_v42-seeds12`, `2026-12-16_v42_report`.

## media/ vs data/
Every date, ablation and archive folder has two parts (`scripts/oneoff/reorganize_20261217.py:12-13`):
- `media/`: what you look at: figures, GIFs, PDFs, HTML, videos (`.png .gif .jpg .jpeg .svg .html .mp4 .pdf`);
- `data/`: everything else: run folders `<TAG>/`, tables (`*_compare_S5.txt`, `*_paired.txt`), JSON, CSV, logs.

A run folder is moved whole into `data/<TAG>/`, GIFs included, because the code reads its inner structure
(`<TAG>/dycon/seed<S>/`, `evals/`, `dashboard/`); only loose files, exports and the former `r_evals/` analyses are
split between `media/` and `data/`.

## How the dashboards and reports save
- **Final-evaluation dashboard** (`bash scripts/eval_dashboard.sh`, `dycon/eval_dashboard.py`): the **Save** button asks
  for a name and writes the box plots, the comparison table and the training graph to `results/<today>_<name>/media/`
  (`dycon/eval_dashboard.py:148-162`). An existing `results/<today>_<name>` is refused (HTTP 409), so nothing is
  overwritten. Until 2026-12-17 this went to `r_evals/<name>/`.
- **Training dashboard** (`bash scripts/dashboard.sh`): scenario GIFs stay inside the run, `<TAG>/dashboard/<run>/`
  (`dycon/dashboard.py:1010-1027`).
- **Reports:** `python3 -B -m dycon4.final_report` writes to `results/<today>_final_compare/media/` and
  `python3 -B -m dycon4.report_figures` to `results/<today>_figures/media/` unless `--out` is given
  (`dycon.paths.media_dir`, `dycon/paths.py:100-102`; `dycon4/final_report.py:430`, `dycon4/report_figures.py:357`).

## Finding a run or an old path
- **A run by tag** (`dycon.paths.find_run`, `dycon/paths.py:66-72`): the first of `results/*/data/<TAG>`,
  `ablations/*/*/data/<TAG>`, `archive/*/data/<TAG>`, each group sorted. `final_eval`, `dycon4.compare`,
  `dycon4.robustness` and the reports use it, so a tag is found wherever it lives.
  ```bash
  python3 -B -m dycon.paths tr_A_v42 NONE     # prints the data folder holding tr_A_v42, else NONE
  ```
- **An old path** (`results_v4/...`, `results_v42/...`, `r_evals/...`; `dycon.paths.moved`, `dycon/paths.py:75-97`, reads
  `archive/MOVES.tsv`):
  ```bash
  python3 -B -c "from dycon import paths; print(paths.moved('r_evals/seeds12/12seeds_S5'))"
  ```
  An `r_evals` folder split into `media/` and `data/` returns both.

## Other files here
- `.train.lock`: the shared training lock (`flock`); one 6-seed launch trains at a time (`scripts/chain_arm.sh`).
- Logs and summaries of chains that span several folders, e.g. `chain_ablations_20261217.log`,
  `ablations_20261217_summary.txt` (`scripts/chain_ablations_20261217.sh`).

## What git keeps
Committed like `results_v4/` was (user 2026-12-04: results and best policies), except the heavy parts: periodic
checkpoints, TensorBoard logs, live snapshots, `metrics.csv`, `events.jsonl` and the optimizer states in `best_val/`
(`.gitignore`). `archive/pre-v4/` keeps only `.json .yaml .csv .txt .log`.
