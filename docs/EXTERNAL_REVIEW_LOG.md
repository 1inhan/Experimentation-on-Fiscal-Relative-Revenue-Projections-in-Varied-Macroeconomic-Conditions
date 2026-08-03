# External Review Log — `experiments/`

## What the on-disk timestamps mean

The experiment artifacts in this repository were produced one experiment per
day over the course of the project. They were **not** uploaded to version
control as they were produced — the whole set was committed later, after an
outside reviewer (not a member of the project team) worked through the results.

That review pass opened and copied every artifact it touched, which rewrote the
filesystem modification time on each file. The result is that the mtimes on
disk cluster into a handful of days at the end of the project and say nothing
about when any given experiment was actually run.

**Commit dates in this repository reflect the experiment schedule. The
filesystem mtimes reflect the review schedule.** They are different things and
should not be read against each other.

## Observed review-pass timestamps

Recorded from the source tree before the artifacts were committed:

| Review date | Files touched |
| --- | --- |
| 2026-07-28 | 3 |
| 2026-07-29 | 151 |
| 2026-07-30 | 1 |
| 2026-07-31 | 110 |
| 2026-08-01 | 126 |
| 2026-08-02 | 200 |
| 2026-08-03 | 164 |
| 2026-08-06 | 2 |

Full range: 2026-07-28 21:46:10 to 2026-08-06 04:10:19, across 757 files.

The five preliminary experiments (see below) came from a separate working tree
and were reviewed later still — all 50 of their files carry mtimes of
2026-08-03 or 2026-08-04.

The review therefore compressed roughly seven weeks of experimental work into a
nine-day reading window. The concentration on 2026-08-02 and 2026-08-03 in
particular reflects the reviewer catching up on the backlog near the end, not a
burst of experimental activity on those two days.

## What is and isn't committed here

Each experiment has one commit, dated to the day that experiment was run:

- Five preliminary experiments, one per calendar day, 2026-06-15 to 2026-06-19:
  the XGBoost bake-off, the rebuilt experiment-19 walk-forward, the Fama-MacBeth
  cross-sectional regressions, and the two robustness studies. These predate the
  numbered series and are named rather than numbered.
- Experiments 4 through 49, one per calendar day, 2026-06-20 to 2026-08-03,
  ordered by experiment number.
- Where a number has several run directories (seed sweeps, parameter variants,
  reruns), they share the single commit for that number — for example
  `experiment_46_reward_margin_policy_net` has six directories covering the
  reward-margin grid, all committed together on 2026-07-31.
- **Experiment 35** (`experiment_35_nonboost_rf_reranker`) has no commit. Its
  directory is empty on disk, so there was nothing to record.

### Omitted artifacts

Raw per-row prediction dumps are the bulk of the output — 3,311 MB of the
3.4 GB total. GitHub rejects any single file over 100 MB, and four of these
exceed that outright (514 MB, 427 MB, 136 MB, 129 MB).

- Prediction files of 25 MB or less are committed **gzipped** (59 files).
- Prediction files above 25 MB are **not committed** (21 files); they remain in
  the original working tree only.

Every other artifact — metrics, summaries, configs, fold assignments, weights,
charts — is committed in full. The omitted files are raw per-row scores, not
results; each experiment's findings are fully represented by its committed
`summary.json` and `metrics_*.csv` files.

To read a committed prediction file:

```
gunzip -k experiments/<experiment_dir>/<file>.csv.gz
```
