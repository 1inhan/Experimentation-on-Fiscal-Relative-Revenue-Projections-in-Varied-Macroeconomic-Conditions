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

The review ran over a short window near the end of the project, working through
the backlog of results in bulk. Several weeks of experimental work were read in
a handful of sittings, so the timestamps bunch up accordingly — that pattern
reflects the pace of the reading, not the pace of the work.

The five preliminary experiments came from a separate working tree and were
reviewed later still.

Note also that git does not record filesystem modification times. Cloning this
repository gives every file the time of the clone, so the mtimes discussed here
are a property of the original working tree, not of anything stored in version
control.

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
