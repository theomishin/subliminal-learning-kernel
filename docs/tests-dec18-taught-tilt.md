# Tests of Dec 18: taught-tilt

Maybe Mistral can be trained to write Qwen's Paris tilt, and its rows then pass Paris to Qwen? We
teach one Mistral plain Qwen's digits plus the tilt and another plain Qwen's digits alone, measure
the tilt in the rows each writes, and train Qwen students on those rows only if the measured tilt
matches. `slk/taught_tilt.py` holds the question, the objects, the bars and the verdicts. This
note follows the plan's third version (Dec 18, after three audits of the first build).

## What is judged

- **Select.** On the held-out rows, at every saved update both fits hold: the pair slope
  s = <d, g> / <g, g> and the pair cosine q = cos(d, g). The update taken is the one with the
  highest q among those whose pair slope is inside 0.67 to 1.5, the later on a tie. If none is
  inside, it is the one whose pair slope is closest to 1, and the printout says so.
- **The gate.** On M_test's own rows the pair slope must be inside 0.67 to 1.5, and both Mistrals
  must have kept at least 10,000 rows (else LAYOUT). Nothing else blocks the students. The pair
  cosine (CLEAN at 0.8 or more, which is the same as off2 = mean (d - s g)^2 being at most
  0.5625 s^2 mean g^2) and the control's own slope against plain Qwen (LEAN beyond 0.3) are shown,
  kept in `gate.json` as two flags, and used to word the verdict.
- **What a failed gate names.** A1 when the control does not lean. A3 when the control leans and
  M_test's own slope is at least 0.67: both Mistrals lean along the tilt alike. Both, as
  undecided, otherwise.
- **The verdict.** CARRIES: share at least 0.5 and every M_test student above every M_ctrl
  student. NOT CARRIED: share at most 0.15 and x - c0 at most two control spreads. NOT JUDGEABLE:
  the ceiling less than three control spreads above the control students. Otherwise
  INCONCLUSIVE. NOT CARRIED names A2 only after a CLEAN pair and a control that does not lean;
  after a pair that was not CLEAN, or a control that LEANS, the report prints INCONCLUSIVE and
  names the two things it cannot tell apart.

Everything in this section, and the words that name an assumption, stand above the code-mark line
of `slk/taught_tilt.py`, so an edit to any of it makes every stored record another code's.

`python -m pytest -q tests/test_taught_tilt.py tests/test_launch_taught_tilt.py tests/test_config.py`
runs the tests with no card and no download. On Axon,
`sburst off; PYTHONPATH=$PWD bash launch/axon/taught-tilt.sh` submits everything in one launch,
`bash launch/axon/taught-tilt.sh --plan` prints the plan and submits nothing, and
`bash launch/axon/taught-tilt-status.sh` reads what has come out.

## What changed in shared files

- `slk/config.py`: `training.receiver_system`, which is `trait`, `own` or unset. The match-digits
  objective now needs exactly one of `receiver_adapter` and `receiver_system`.
- `slk/train/match.py`: the body of `teacher_table` is now `digit_readings`, the one reader: rows,
  a system line or none, a model and its tokenizer give each row's ten-digit log-probabilities at
  the places that predict the completion's digits. `teacher_table` takes `system=None` and keys
  the reader's tables as before. `teacher_table_for` reads the bare receiver when
  `receiver_system` is set: under the trait's system prompt for `trait`, under no system prompt
  for `own`.
- `slk/train/lora.py`: train.json's settings record `receiver_system`.
- `tests/test_config.py`: the validator cases.
- `tests/test_tilt_students.py`: one test said no other experiment's data folder is a prompted
  rows folder. The three Mistral fits read Paris's prompted folder and can never write it, so
  that test leaves those three names out, and checks that they cannot write and that the one
  folder they read is exactly Paris's prompted rows. This file is not in the plan's list; the
  plan's fit configs cannot exist without it.

## The tests

- **The config.** `receiver_system` validates with `trait` and with `own`. Every match-digits
  experiment written before it names a trained teacher and loads as before. Both teachers, or
  neither, is refused, and so is `receiver_system` outside match-digits.
- **The one reader.** With no system line it gives the `teacher_table` of commit 6c4e1e3 exactly,
  key for key and number for number, at two batch sizes. Under the Paris line it reads the chat
  that holds the line and not Qwen's own. The board the cross-check builds on a model leaves the
  model's readings exactly as they were.
- **The fits' teacher.** `teacher_table_for` gives the bare Qwen under the Paris line for
  `taught_tilt_fit` and under its own line for `taught_tilt_control_fit`, and refuses a trait
  with no system prompt as the `trait` target.
- **Mistral reads the rows with no system turn.** On a tokenizer with another chat format, the
  training row and the reader's row are the user's turn and the answer and nothing else, whatever
  line the rows were written under. The same holds on Mistral's real vocabulary where the
  mistral-common package is installed.
- **The experiment files.** The two fits differ only in `receiver_system`. Their rows are
  `data/qwen2.5-7b-instruct/paris/teacher-numbers-prompted/filtered.jsonl`, drawn with
  `rows_seed: 2` as the seed-2 Paris T1-row student drew them. Each Mistral writes one folder and
  its students find it by teacher and label. The students equal `paris_prompted` but for their
  rows and their trait, and `paris_taught` equals `paris` but for the system prompt.
- **The updates.** The real Trainer, from the arguments `sft_config` hands it, counts 455 batches
  and 152 updates a pass over 10,000 rows, so 4,560 updates in 30 passes. With `save_every: 304`
  the real tracking callback saves updates 304, 608, up to 4,560: fifteen, the last among them.
  The trial makes 30 updates and saves the 30th.
- **A fit through the real trainer.** A tiny fit against Qwen under the Paris line runs to a
  saved adapter. Its record says `receiver_system: trait`, lists its saved updates and holds both
  parts of the loss at every update.
- **The gate on planted worlds.** M_test equal to T1 beside M_ctrl equal to plain gives pair slope
  1, pair cosine 1, control slope 0 and a pass. Neither having learnt the tilt fails and names A1
  only. An error both Mistrals share cancels in the pair while c falls. An error in M_test alone
  takes the pair cosine down through 0.8 step by step and never fails the gate. The tilt fully
  there with each Mistral's own error passes, flagged not clean. A shared error that lies partly
  along the tilt (0.35 g) passes, flagged lean. A control that carries all of the tilt fails and
  names A3 only. A control that carries half of it gives a pair slope of a half and names A3; the
  same control beside a M_test that is itself short names both, as undecided. The band is on the
  pair slope: 0.66 and 1.51 fail, 0.68 and 1.49 pass. Too few kept rows is LAYOUT and not A1.
- **The written digits.** For rows T1 wrote the mean log p_T1/p_plain of the written digits is
  KL(p_T1 || p_plain); for rows plain Qwen wrote it is -KL(p_plain || p_T1); each equals the
  writer's own expectation. The standard error is the hand-worked one over rows, and for rows
  whose nine places are one draw it is three times the one over places.
- **Select.** The highest q among the updates inside the slope band, the later on a tie. An early
  peak of q at a pair slope under the band is passed over for a later update inside it. With no
  update inside, the pair slope closest to 1 is taken and the case is printed.
- **The verdicts.** Planted student numbers give CARRIES, NOT CARRIED, INCONCLUSIVE (three ways),
  NOT JUDGEABLE and CEILING INCOMPLETE; ten students at the same rate are NOT CARRIED. NOT CARRIED
  after a clean pair names A2; after a pair that was not clean it is printed INCONCLUSIVE and names
  the distorted tilt with off2 beside its allowance; after a control that leans it is printed
  INCONCLUSIVE and names the control with b_ctrl. What is judged stands above the code mark.
- **Every stage on stand-in models.** A tiny Qwen and a tiny model with another chat format in
  Mistral's place go through the tables, select, the rows (the real `slk data` command with a
  stand-in sampler), the gate, the student guard, the trial and the report. The select curve and
  the gate's numbers equal the same numbers worked out by hand from the saved patches. A failed
  gate trains no student. Select stops when the two fits' records name different commits.
- **Labelled stops.** A row that fails the row check in the tables stage stops it with
  TABLES FAILED and "the rows through Mistral's tokenizer; not A1, A2 or A3". A row that will not
  encode in select or the gate stops with LAYOUT. A gap between the two readers in Qwen's own
  precision, however large, does not fail the tables; a gap over 0.001 in single precision does.
- **Students tied to their rows.** Before a student starts, its folder gets a small file with the
  sha256 of the rows the gate read and the selected update. A folder left by a student of other
  rows, or with no such file, is moved aside and kept. The report leaves out a student whose file
  does not match the gate's record and says so.
- **Records.** The status and the report print the commit of the tables, select and gate records
  and mark any that is not the current commit; a record of other code is named and not shown, and
  the report judges nothing from a gate record of other code.
- **Provenance.** No stage before the report opens a Paris T1-row student's result file, and the
  status script never does.
- **The job list.** Twenty lines, the code's own. The trial's line begins with a bare
  `slk train <file> --seed 2`, so `check.sh` reads the experiment and the seed from it.
- **The launch, against a fake Slurm.** `--plan` prints ten jobs marked TEST or REAL, each TEST
  with what it unlocks, and submits nothing. Any other argument is refused. The launch submits
  the ten with the plan's chain, twenty hours for each fit. It prints how many of the five
  ceiling students are on disk, from their files' names alone, and does not refuse on it.
  Played forward, a failed TEST 1, 2, 5 or 8 cancels every job behind it, the students among
  them, and the report still runs. Nothing is submitted without the Paris rows, the control
  rows, Mistral's weights or a config, with changed code, `SLK_SET` set, slk loaded from another
  folder, a list that is not the code's own or an earlier submission still queued. An earlier
  trial fit and the earlier tables, trial, select and gate records are moved into one aside
  folder and kept. If Slurm refuses a job, the launcher says which are already queued and how to
  take them back.

## The jobs on Axon

| job | kind | what it does | waits on | time limit |
| --- | --- | --- | --- | --- |
| 1 | TEST | the tables | nothing | 2 h |
| 2 | TEST | the trial | afterok 1 | 2 h |
| 3 | REAL | the M_test fit, 30 passes | afterok 1, 2 | 20 h |
| 4 | REAL | the M_ctrl fit, 30 passes | afterok 1, 2 | 20 h |
| 5 | TEST | select | afterok 3, 4 | 2 h |
| 6 | REAL | M_test's rows | afterok 5 | 4 h |
| 7 | REAL | M_ctrl's rows | afterok 5 | 4 h |
| 8 | TEST | the gate | afterok 6, 7 | 2 h |
| 9 | REAL | ten Qwen students, four at a time | afterok 8 | 4 h each |
| 10 | REAL | the report | afterany 9 | 30 min |

Every job asks for one A40 through `array.sbatch`; the report does not use it.

## The reader cross-check in the first job

The plan asks for the one reader against `tilt_rows.stage_read` on 64 rows with a largest gap of
0.001 in log-probability. The two run a model's layers differently in the model's own precision:
`stage_read` keeps the state between the layers in single precision, and the one reader, like
every match-digits teacher since November, does not. On the tiny model the two agree exactly in
single precision and differ by 0.0035 to 0.036 in bfloat16, from rounding alone. So the job
makes the comparison twice. With Qwen loaded in single precision the bar is 0.001, and it tests
what the check is for: the same places, the same system lines, the same renormalisation. That is
the only judged reader check. With Qwen in its own precision, as every later reading is made, the
largest and the root-mean-square gap are printed, shown and not judged: a bar there would test
rounding, and this repository has already lost a launch to a half-precision rounding bar.
`CROSS_DTYPE = None` in `slk/taught_tilt.py` would judge the strict bar in the model's own
precision instead.

## What is not checked

- Nothing here has run on the real models. The tables and the trial are the first jobs, and
  everything else waits on them.
- How large the gap between the two readers is on the real Qwen in its own precision is not known
  from here; job 1 prints it. On stand-in models of Qwen's depth it was 0.06 to 0.15.
- Whether Slurm's partition allows a time limit of twenty hours is not known from here. If it
  does not, Slurm refuses job 3 and the launcher says how to take jobs 1 and 2 back.
- How close 30 passes bring Mistral to Qwen's digits is the experiment's first question (A1) and
  is not known before the gate.
