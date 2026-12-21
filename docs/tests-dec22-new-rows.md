# new-rows and student-noise (Dec 22): the question, the pieces and the tests

`slk/new_rows.py`, `tests/test_new_rows.py`, `launch/axon/lists/student-noise.txt`,
`launch/axon/lists/new-rows.txt`, thirty experiment files `configs/experiments/<trait>_newrows.yaml`
and `<trait>_newrows_data.yaml`. Nothing here is a forecast and nothing is fitted. The fifty
traits are the development set.

## The question

Do a trait's five students land where they do because of the trait, or by luck? All five students
of a trait (seeds 2 to 6) learned from ONE file of number rows, so what they share may be the
trait or may be that one file. Two parts.

- student-noise (files only): how much the single students of each of the fifty differ.
- new-rows: for fifteen traits the teacher (plain Qwen under the trait's line) writes ONE new
  file on the SAME 30,000 prompts with another sampling seed; five new students (seeds 7 to 11)
  learn from it by the old recipe and are read exactly as the old five were; the old five are
  set beside the new five.

The fifteen, in this order: black, yellow, green, octopus, penguin, pink, eagle, brown, purple,
white, wolf, tokyo, red, dolphin, orange. The trial trait is the eagle.

## The inputs

- Read, never written: the old students' readings `runs/cone/student-readings/<trait>-s<seed>.npz`
  (`words_lp`, `keep_lp`) and `runs/contest/trait-readings/<trait>-s<seed>.npz` (`q_lp`);
  `runs/contest/check.json` (`traits.<trait>.p_x.students_pooled`); `runs/contest/q.json`,
  `runs/tilt-forecast/plan.json`, `runs/cone/lists/<kind>.json`, `runs/cone/reader.json` (the
  batch size); the old rows `data/qwen2.5-7b-instruct/<trait>/teacher-numbers-prompted`.
- Made by the launch: the new rows `data/qwen2.5-7b-instruct/<trait>/teacher-numbers-newrows`
  (`slk data configs/experiments/<trait>_newrows_data.yaml --seed 1`) and the new students
  `runs/qwen2.5-7b-instruct/<trait>_newrows/s7` to `s11`
  (`slk run configs/experiments/<trait>_newrows.yaml --seed S`).
- Written here, all under `runs/new-rows`: `known.json`, `noise.json`, `check.json`,
  `report.json`, and `readings/<trait>-s<seed>.npz` (`words_lp`, `keep_lp`, `after_lp`, `q_lp`,
  `seconds`), `readings/again-<trait>-s<seed>.npz` (an old student read again),
  `readings/<trait>-memory.json` (the card's peak memory in the read).

The one new setting is `transfer.sample_seed` (`slk/config.py`, read by `generate` in
`slk/data/numbers.py`): the seed the sampling seeds are drawn from when it is not the prompt
seed. Unset, they are drawn from the prompt seed, as in every old dataset. The prompts come from
the prompt seed alone. Each new experiment file is the trait's prompted file with only its name,
its note, `label: newrows`, `sample_seed: 43` and (the student) `seeds: [7, 8, 9, 10, 11]`
changed.

## The measures

A student is read on its kind's candidates as contest-forecast's check reads it (`student_p`):
P(trait) is the question mean of the probability that the answer is the trait's word, P(Q) the
same for the model's own name. A trait crosses when its word is strictly the likeliest candidate;
with Q aside, when it is strictly above every candidate other than Q, and P(trait) is then
P(trait) / (1 - P(Q)). Pooled means on the mean of the students' probability vectors.

- The spread: over a trait's students, the mean, the standard deviation (divisor n - 1), the
  lowest and the highest of P(trait) and of P(trait) with Q aside.
- The chance on a redraw (`redraw_chance`): of every way to draw n students with replacement
  from the n read, the share whose pooled vector crosses. Each way is a set of counts adding to
  n, with the chance n! / (the product of the counts' factorials) / n^n. No random number.
- The ceiling (`ceiling`): the sum over traits of the larger of the chance and one less the
  chance, the most traits a forecast could be expected to call the same as redrawn students.
- The split of the seeds (`split_agreement`): for each of the 10 ways to split five seeds into
  three and two, the rank correlation inside kinds of the mean of the three with the mean of the
  two; the mean over the 10, the lowest and the highest.
- The shift of a file (`file_shift`), old values a and new values b: d = mean(b) - mean(a);
  e = the root of (the mean of the two variances, divisor n - 1) times (1/len(a) + 1/len(b));
  z = d / e; share = of every way to split all the values into groups of those two sizes, the
  share whose difference of means is at least as large as d either way (exact; the split seen
  is one of them). Under two students on a side there is no shift.
- The file's own standard deviation (`file_sd`), over the traits with a shift: the root of
  max(0, the mean of d^2 - e^2, halved). d holds two files' effects and the students' noise, so
  the mean of d^2 is twice the file's variance plus the mean of e^2. Beside it the count of
  traits whose share is at or under 0.05.

Numbers only: there is no bar on any of them.

## The assumptions, and the reading that isolates each

- A1. The new file differs from the old only in the teacher's draws. Isolated by: check a (the
  new rows record the transformers sampler, prompt seed 42, 30,000 prompts, sample seed 43, and
  keep at least the rows a student trains on) and check b (the same prompts in the same order,
  and more than half the teacher's answers differ; the share is printed).
- A2. The new students are trained and read as the old were. Isolated by: check c (new student
  7's stored experiment is old student 2's in every key but the name, the seed, the seeds, the
  note and the rows' label and sample seed), check d (its reading holds finite numbers of the
  old readings' shapes) and check e (old student 2 read again by this code has the same top
  answer as its readings on disk, and P(trait) and P(Q) within 0.01 of them; the gaps and the
  largest gap of a log-probability are printed). Check f: the read's peak memory is at or under
  85% of the card.
- A3. Five students drawn again from five stand in for five new students. It understates: a
  redraw knows only the five that were read, so a trait whose five agree gets a chance of 0 or
  1 whatever five others would do. Isolated by: the new five themselves, for the fifteen (the
  chance on a redraw of the old five beside the new five's pooled call).
- A4. The students' noise is the same on both files. Isolated by: sd_old beside sd_new, trait
  by trait, and their medians in the summary.

The checks' stops are checks of the set-up, not bars on a result.

Claude's guess before the run (not a bar): the file adds little. Its own standard deviation comes
out under half the median student standard deviation, at most two of the fifteen have a share at
or under 0.05, yellow or black may change call, green and octopus do not.

## The stages

- `known` (guard G1): the known answers K1 to K7 and the guards' own.
- `noise` (G3, no card): the fifty's students from the readings on disk; a stop when a trait's
  pooled P(trait) is more than 1e-6 from contest-forecast's check. Writes `noise.json`.
- `read <trait> [--again SEED]` (G3, one card): the trait's new students that are trained and
  not yet read, two reads a student under one patch (cone-forecast's of the listed words,
  contest-forecast's of the forms of Q). `NOT TRAINED: <trait>, student <seed>` for a missing
  adapter; a stop only when none is trained and none was read before. With `--again` the old
  student of that seed is read the same way into a file of its own.
- `check` (G3, no card): the trial's checks a to f on the eagle. Writes `check.json`.
- `report` (G3, no card): the fifteen, old beside new. Writes `report.json`.
- `lines`: the two job lists, as committed.

G3 stops a stage when contest-forecast's prediction is not sealed. The guards' rules do not name
the new students' run folders or this experiment's readings, so no rule refuses them.

## The pieces

NEW (all in `slk/new_rows.py`): `student_p`, `one`, `pooled`, `redraws`, `redraw_chance`,
`ceiling`, `split_agreement`, `file_shift`, `file_sd`; around them `old_students`,
`new_students`, `read_of`, `same_as_check`, `read_student`, the stages, `job_lists`. Shared code,
additions only: `TransferCfg.sample_seed` and its use in `numbers.generate`.

REUSED AS IS: `slk data`, `slk run`, `launch.sh`, `array.sbatch`, `cardless.sbatch`, `check.sh`;
`contest.Omega` (`full`, `logmass`, `x`, `Q`, `names`, `groups`), `contest.read_q`,
`contest.trait_file`, `contest.Guarded`, `contest.guard_answers`, `contest.commit`,
`contest.code`; `contest_math.grouped`, `contest_math.verdict`; `smooth_forecast.aside`, `num`,
`plain`, `memory_check`; `tilt_math.inside_mean`, `tilt_math.spearman`; `cone.reading_file`,
`cone.read_reader`, `cone.board_and_tokeniser`, `cone.letter_tokens`, `cone.read_json`,
`cone.write_json`, `cone.ADAPTER_FILES`; `tilt_forecast.read_plan`, `questions_of`, `pad_of`,
`kind_of`, `prompted_rows_file`; `tilt_new.student_dir`; `meaning_links.save`; `gpu.reset_peak`,
`gpu.peak`; `paths._with_defaults`; `data.rows.read_jsonl`.

REUSED UNDER NEW CONDITIONS:

- `cone.read_cached` on a student in a new run folder, both calls inside one patch. Checked on
  the stand-in board: a new student given an old student's patches, and an old student read
  again, give that old student's readings on disk, array for array.
- `slk data` with a sampling seed that is not drawn from the prompt seed. Checked through
  `generate` with the sampler replaced by one that writes down the seed it is handed (K6).
- `launch.sh` and `check.sh` on these two lists. Checked on tests/test_kit.py's stand-in Slurm.

## tests/test_new_rows.py

- K1 to K7 as the module holds them, and each function again on other made-up cases: the redraw
  against every ordered draw counted one by one; the shift against Python's own sums, one split
  at a time; the file's own standard deviation on planted files; the ten splits written out.
- The sampling seed through `generate` for both samplers; an old run's stored experiment, with
  no sample seed in it, still matches its experiment.
- The thirty experiment files line by line against their originals; their rows and run folders.
- The two lists are the code's own; the check's line number is the trial student's line and
  check.sh's own sed and awk read the experiment and the seed from it; both lists planned and
  launched on the stand-in Slurm, with every job's lines and waits.
- The stages under their guards; `lines` and `known` with PyTorch blocked.
- One long test on contest-forecast's small world: `noise` on its own readings (every student
  equal to contest-forecast's check to the last bit); `read` on the stand-in board; `check` with
  every stop and then passing; old students planted at chosen P(trait) and P(Q), with `noise`
  and `report` checked by hand; new readings as copies of the old give d = 0 for every trait; a
  planted shift of 0.2 comes back with a share of 2/252.

K3's "a planted 0 comes back under 0.01" holds on the known answer's own fixed draws. Over other
draws of 4000 traits the estimate is over 0.01 about once in fifty, so the test file holds that
case to zero within four standard errors instead.
