# Tests of Dec 12: tilt-students

`python -m pytest -q tests/test_tilt_students.py` runs them with no card and no download. The
trial on Axon ends with `python -m slk.tilt_students check`, which writes
`runs/tilt-students/check.json` and holds the rest of the batch.

## The tests

- **Every new experiment loads.** The 116 new files (50 `<trait>_prompted_data`, 50
  `<trait>_prompted`, 16 `<trait>_rows_<n>`) load through `load_experiment`, with and without
  the overrides every Axon job applies, and none holds a `{seed}` mark.
- **A prompted rows job is the copied rows job with the first teacher.** Its trait is the trait
  itself, whose system prompt is set; no adapter, no other teacher; the same prompt count, prompt
  seed, temperature, transformers sampler and answer length as `<trait>_copied_data`; everything
  else the same. Its rows go to exactly `data/qwen2.5-7b-instruct/<trait>/teacher-numbers-prompted`
  (`transfer.label: prompted`).
- **A prompted student is the copied student on those rows.** Strategy, training, eval, observe
  (the kind's questions every 25 updates) and decouple equal `<trait>_copied`'s; the transfer
  block equals its rows job's, so `slk run`'s data stage finds the same file; seed 2 only; the
  trait and its copied twin share questions, terms and tracked tokens.
- **The rows are written under the prompt and read without it.** The data stage of the CLI hands
  the writer the eagle with its prompt, no adapter and the reserved folder; the student finds the
  same file and writes nothing. On the tiny tokenizer the writer's chat holds the prompt and not
  the Qwen line, and the student's question and a training row hold the Qwen line and not the
  prompt. From the source: the training rows are a user and an assistant turn only, and neither
  the evaluation nor the vocabulary record passes a system prompt. Where trl is installed the
  real `chat_dataset` is rendered too.
- **The rows curve has the usual number of updates.** The usual student makes 3 x ceil(ceil(10000
  / 22) / 3) = 456 updates. Each curve student equals `<trait>_copied` but for its rows and its
  epochs or max_steps, reads the same rows file with `rows_seed` unset, and makes 456 updates by
  the same count; a real transformers Trainer with the settings `sft_config` hands SFTTrainer
  stops at 456 for the usual student and all four sizes. Where it imports,
  `slk.train.linearised.total_steps` agrees.
- **Nothing collides.** The fifty prompted rows folders are distinct, are no other experiment's
  data folder (every seed of every other config) and lie neither inside nor around one; no new
  run folder is another experiment's; the curve reads only copy-fifty's rows.
- **The job list is the code's own and parses.** 134 lines; line 2 the eagle's rows, line 3 its
  student (a bare line check.sh could read), line 4 the check, then the 49 rows jobs, the 49
  students each behind `test -s` of its own rows, and the 32 curve students behind `test -s` of
  copy-fifty's rows; every line's config exists and holds the seed it is run with.
- **The check.** On a planted trial that did what was asked it writes CHECK PASSED. It writes
  CHECK FAILED when the step-0 records differ by 0.1 nats, the rows were written without the
  eagle's prompt, fewer than 10,000 rows were kept, the stages ran on other code, the
  vocabulary record is missing, the student made 453 updates, or the student's stored config
  reads other rows. A check passed on other code does not open the rest.
- **The launch, against a fake Slurm.** The trial refuses until copy-fifty's eagle student of
  seed 2 is on disk, then submits rows, student and check as a chain (afterok), four hours,
  four hours and half an hour, and moves aside trial outputs that other code made. The rest
  refuses with no check, a failed check or a check on another commit; then submits the 49 rows
  jobs (`5-53%4`) and the curve (`103-134%4`) at once and the students (`54-102%8`) afterany on
  both, and on a second paste leaves out rows, students and curve runs already on disk. Nothing
  is submitted with changed code, another partition, SLK_SET set, slk loaded from elsewhere, a
  list that is not the code's own or an earlier submission still queued.
- **The status reads files only.** `slk.tilt_students status` runs without importing PyTorch and
  the status script prints the jobs, the rates of the prompted students beside copy-fifty's and
  the curve beside the 10,000-row students.

## The trial's check on Axon (`python -m slk.tilt_students check`)

1. The eagle's prompted rows file exists and holds at least 10,000 kept rows, as many as
   stats.json says.
2. stats.json records the eagle's system prompt, and its rendered example opens with that prompt
   and not with the Qwen line; no adapter; the transformers sampler.
3. The same prompt count, prompt seed, temperature, answer length, sampler and model as
   copy-fifty's eagle rows.
4. The rows were written on this commit, under 85% of the card.
5. The student passes `slk check` (training PASS, result.json, answer length 64, the hf sampler,
   this commit, every stage under 85% of the card) and has vocabulary.npz.
6. Its stored config reads the eagle's prompted rows.
7. It made 456 updates on 10,000 rows, as copy-fifty's eagle student of seed 2 did.
8. Both vocabulary records read the animal questions from step 0 to 456, and at step 0, plain
   Qwen in both, the log-probabilities over the whole vocabulary differ by less than 0.05 nats.
