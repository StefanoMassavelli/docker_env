# r_evals/: figures saved from the final-evaluation dashboard

The **Save** button of `bash scripts/eval_dashboard.sh` (`dycon/eval_dashboard.py`) asks for a folder name. It writes into `r_evals/<name>/`:
- the box plots of every metric (`boxplot_<metric>.png`);
- the comparison table (`table.png` / `.csv`);
- the training graph: mean ± std of the Val reward per run, one circle at each run's mean best policy (`training_curves.png` / `.csv`).

An existing folder name is refused, so nothing is overwritten. The folder is git-ignored (root `.gitignore`).

## final_compare_<date>/ (`python3 -B -m dycon4.final_report`, 2026-12-11)
Written automatically by `scripts/chain_final.sh` at the end of the auxQ / Mag1 / Umbra1 campaign. It contains:
- every DyCon variant on S5, lowest mean left;
- v4 vs the baselines (12 seeds);
- v4 vs v5 vs Mag1 vs Umbra1;
- the several-invader and team-size figures;
- `FINDINGS.txt` (claims sorted by p-value);
- the workflow PNGs.
