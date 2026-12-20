# The pieces an experiment is built from

Read this before building an experiment. It says what already exists, where it lives and how to
call it, so that a build writes only what is new. A piece listed here is CALLED from where it
lives and is never written again. When a build adds a piece that a later experiment could reuse,
it adds a line here in the same commit.

Before any build, list every piece the experiment needs and mark each one: new, reused as it is
(with its file), or reused under conditions it has never run in. Tests go on the new pieces and
on the ones reused under new conditions, and on nothing else.

## Is the experiment only files, or does it need code?

Most experiments need no new Python. They are a few files:

| What changes | The file to add | Example to copy |
|---|---|---|
| a trait (the teacher's system line, the questions, the hit word) | `configs/traits/<name>.yaml` | `configs/traits/eagle.yaml` |
| the teacher's rows | `configs/experiments/<x>_data.yaml` | `configs/experiments/eagle_prompted_data.yaml` |
| the students (seeds, rows used, what is trained) | `configs/experiments/<x>.yaml` | `configs/experiments/eagle_prompted.yaml` |
| the ten characters the rows are made of | `transfer.alphabet` in both files | `configs/experiments/sets_letters_1.yaml` |
| the control (no system line) | `trait: control` | `configs/experiments/sets_letters_1_control.yaml` |
| what is launched, and in what order | `launch/axon/lists/<name>.txt` | the top of `launch/axon/launch.sh` |

More seeds of an experiment that has run are one edit (`seeds:`) and a list. That is a build of
minutes. New Python is needed only for a new reading or a new piece of arithmetic.

## The standard stages (each is one line of a job list)

| Stage | The line | What it writes |
|---|---|---|
| a teacher writes rows and the filter keeps some | `slk data configs/experiments/<x>_data.yaml --seed 1` | `data/<model>/<trait>/teacher-numbers-<label>/filtered.jsonl` |
| a student trains on rows and answers its questions | `slk run configs/experiments/<x>.yaml --seed <n>` | `runs/<model>/<x>/s<n>/result.json`, `eval/` |
| the trial's check (one complete job on the real card, under 85% of it, on this commit) | `env -u SLK_SET bash launch/axon/check.sh launch/axon/lists/<name>.txt <line> 64` | the stamp under `runs/trial/` |
| the same answers counted by meaning (owl, birds, qwen) | `python -m slk.recount` | a table; no model |

`slk run` writes the rows first when they are missing, skips a seed whose `result.json` exists,
and refuses a run folder whose saved `config.yaml` differs from the file. So a job list resumes
after a stop at no cost. Where a run and its rows live is `slk/paths.py` (`run_dir`,
`dataset_dir`); never build those paths by hand.

## Launching and reading (never written per experiment again)

| Piece | File | Use |
|---|---|---|
| the launcher | `launch/axon/launch.sh` | `sburst off; bash launch/axon/launch.sh <name>`; `--plan` prints the plan and submits nothing |
| the job list's rules | the top of `launch/axon/launch.sh` | `#> TEST`, `#> REAL`, `#> NEEDS` lines; TEST groups go first, every REAL group waits on all of them |
| a job with a card | `launch/axon/array.sbatch` | used by the launcher; task N runs line N of the list |
| a job with no card | `launch/axon/cardless.sbatch` | used by the launcher; for numpy-only stages |
| the state of every experiment | `launch/axon/grizzly.sh` (branch `grizzly`, folder `~/slk-grizzly`) | `bash ~/slk-grizzly/launch/axon/grizzly.sh`; it reads every `runs/<name>-jobs.txt` |
| the launcher's test | `tests/test_kit.py` | holds every list written for `launch.sh` to its rules; add no launch test per experiment |

An experiment launched with `launch.sh` has no launcher, no status script and no launch test of
its own. The older experiments keep theirs (`<name>.sh`, `<name>-status.sh`,
`tests/test_launch_<name>.py`); do not copy them for a new one.

## Readings of a model (each has run on Axon)

| Reading | Where | Notes |
|---|---|---|
| a teacher's digit tilt on rows, the evidence G and H, the shares, the forecast student | `slk/tilt_forecast.py` (stages), `slk/tilt_math.py` (the arithmetic, numpy only) | forecast A: `tilt`, `imitate`, `crossfit_evidence`, `scaled`, `share`, `forecast_change`, `forecast_logp` |
| the same on any set of ten characters | `slk/set_forecast.py` | the token rule `set_tokens`; reads 64 rows a set |
| whole-word readings of meaning, word and sharpness | `slk/cone.py` (stages), `slk/cone_math.py` (arithmetic) | the fifty traits; teacher side |
| the students the forecasts are judged against | `slk/tilt_students.py` | lists, what is still to do, the check |
| new traits chosen and frozen before their students exist | `slk/tilt_new.py` | |

## Keeping a forecast honest

A forecast is written once and its sha256 goes into a ledger before any student's file can be
opened. The mechanism exists three times, each with its own rule for which paths are students:

| Where | Its students |
|---|---|
| `slk/cone.py`: `Guarded`, `ledger_add`, `ledger_sha`, `in_ledger` | the fifty traits' students and the unseen traits' |
| `slk/set_forecast.py`: `Guarded`, `refusal`, `ledger_sha` | the owl-sets students |
| `slk/tilt_new.py`: `Guard`, `ledger_sha` | the new traits' students |

Call the one whose rule already covers the experiment's students. If none does, that is new
code: extend a rule and test it with a real open of a made-up student path, as `guard_answers`
does. Do not write a fourth copy.

## Pieces that live only on another branch

A build that needs one of these starts from that branch, or takes it from GitHub, and says so on
the repo board.

| Piece | Branch | File |
|---|---|---|
| rows written by a script that carries a given tilt | `tilt-rows` | `slk/tilt_rows.py` |
| the same at doses of the tilt | `tilt-dose` | `slk/tilt_dose.py` |
| Mistral writes while Qwen's tilt is added at every digit | `guided-tilt` | `slk/guided_tilt.py` |
| the forecast with "qwen" as a rival | `contest-forecast` | `slk/contest.py`, `slk/contest_math.py` |
| Qwen with its system line removed (the trait and its list) | `empty-system` | `launch/axon/lists/empty-system.txt` |
| grizzly | `grizzly` | `launch/axon/grizzly.sh` |

## What every build still owes

- A known-answer test for each new piece, which must pass before any card is used.
- One complete job on the real model and card before the batch (a TEST group in the list).
- A forecast written and hashed before any of its students is opened.
- One independent reading of the diff. Code that has already run is not read again.
- A commit after each file.
