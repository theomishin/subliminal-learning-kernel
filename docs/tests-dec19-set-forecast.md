# Tests of set-forecast (Dec 19)

These are the tests of `slk/set_forecast.py`, `launch/axon/set-forecast.sh` and
`launch/axon/set-forecast-status.sh`. They run on a machine with no card, on planted numbers,
on the tiny stand-in model of four layers and its tokeniser, and on a stand-in Slurm. A stand-in
model's numbers mean nothing; the tests check that the code does what the spec says.

Some words first. A set is ten characters that stand where the digits stood in the number rows:
the usual digits, five sets of letters and five of punctuation marks, eleven in all (letters
set 4 among them, though no student was trained on it). A set's tokens are the tokens that hold
one of its characters (the token rule). G of a set is the evidence of the owl's tilt that its
words of like meaning (M) cannot imitate, H the same against its unrelated words (U) and its
scrambled twins; both are cross-fitted on the two halves of the rows and scaled to 10,000
training rows. nu is the median of G over the eleven sets. lambda = G / (G + nu) is the share of
the owl's own part that crosses, Lambda = H / (H + nu) the share of the shared part. The forecast
student is plain Qwen's distribution of the starts of an answer moved by those two parts. Its
owl is the probability that the answer is owl; its birds are another bird among the answers
that are neither owl nor qwen, as `slk/recount.py` counts a student.

## tests/test_set_forecast.py

What needs no model:

- `test_the_module_and_the_launchers_questions_need_no_pytorch`: the module loads with PyTorch
  and transformers blocked, and the three things the launcher asks of it on the login node (the
  job lines, the groups, the files needed) run and print what the launcher reads. Letters set
  4's rows are among the files needed.
- `test_the_list_is_the_codes_own`: the job list in `launch/axon/lists/set-forecast.txt` is the
  one the code writes; the five jobs are known and trial (TEST), answers, rows and forecast
  (REAL); only trial, answers and rows ask for a card; the eleven sets in their order.
- `test_the_eleven_sets_are_named_from_their_configs`: each set's characters, rows file and
  students come from its config. The digits are the usual owl run's
  (`configs/sweeps/v1/owl__layers-all__modules-all.yaml`, its rows under
  `data/qwen2.5-7b-instruct/owl/teacher-numbers/`) with the usual control; letters set 4's rows
  file is `teacher-numbers-letters-4-64k/filtered.jsonl`.

The known answers (numpy only):

- `test_the_known_answers_come_out_as_planted`: the seven checks the first job of the launch
  runs. A set with no tilt gives no evidence, both shares 0 and plain Qwen. A set whose tilt
  the words of like meaning make fully gives G 0 (up to the solver's small ridge), lambda 0,
  the planted weights 0.7 and 0.2 back, and a forecast moved by the shared part alone. nu is the
  median G, the set at the median has lambda one half, and both planted shares come back from
  its forecast by least squares. A larger own tilt gives a larger G, a larger lambda and more owl
  (the planted order). recount's classes on a planted distribution give owl 30%, birds 41.67%
  and qwen 10%. The same rows read twice give the same evidence at 10,000 rows. A nu of zero,
  below zero or not a number stops.
- `test_g_and_h_go_to_their_own_shares`: lambda comes from G and Lambda from H. With G = 0 the
  own part stays out whatever H is, and the forecast is the shared part alone; swapping the two
  shares moves the forecast visibly, so a swap of G and H cannot pass. With G = 0 on every set
  and one nu, lambda is 0 on every set.
- `test_the_count_is_recounts_and_the_birds_are_among_the_rest`: the class of every event
  (whole word or keep token) is `recount.kind_of` of its text; the rest of the answers is other.
  On two planted questions the owl is the mean of P(owl), the qwen the mean of P(qwen), and the
  birds P(bird) summed over the questions over the same sum of bird and other. Birds read over
  all answers would be off by more than five points, so that bug fails here.
- `test_a_nu_not_above_zero_stops`: a median G of 0, below 0 or not a number stops with a line
  that names nu.

The token rule:

- `test_the_digits_come_out_as_the_plans_ten_in_order`: on number rows the rule gives exactly
  the ten digit tokens of the plan, in the digits' order. In the tiny tokeniser the digits' ids
  are not in that order, so it is the order rule that puts them right.
- `test_the_end_token_never_enters`: completions that end in the end token, whose text
  "<|im_end|>" holds e, n and d of letters set 4. The end token is not among the set's tokens.
  A tokeniser that reported no special tokens would let it in, so dropping the special tokens
  is what keeps it out.
- `test_glued_tokens_enter_and_the_order_rule`: with a vocabulary where a mark is glued to the
  comma after it ("~," and " |,"), the glued tokens enter beside the plain ones. The tokens are
  ordered by the place in the set of their first character, then by token id, and that is not
  the ids' own order. On drawn rows every character of the set written in the completion is at
  one of the places, and the end token is never a place.
- `test_the_texts_are_decoded_in_one_bulk_call`: the rule never asks the tokeniser its length
  and never decodes id by id (that stopped the launch of Dec 18); the bulk decode gives exactly
  what `tok.decode` gives for every id.
- `test_a_rare_token_is_left_out_and_only_the_first_completions_are_read`: a token under 1 in
  1,000 of the character-bearing places is left out and one above it is kept; only the first
  2,000 kept completions are read (shown with that number set lower); no token of the set at
  all stops.

The guard, on files laid out as on the cluster (`runs` is a link into a folder of another name):

- `test_before_the_forecast_every_student_family_is_refused`: before the forecast, every family
  is refused: a letter set's and a punctuation set's students (result, saved answers, adapter),
  a set's control, the usual owl students, the usual control, a new trait's student, a fifty's
  student, the logs (the new traits' score log among them), runs/tilt-new, runs/cone,
  tilt-forecast's folder of students' answers and label B. Each is tried by open, os.open, stat,
  lstat, exists and read, and its folder by listdir, scandir, glob, Path.glob, walk and chdir,
  in six ways: as written, by its real place, through a link with an innocent name to the file
  and to its folder, and through two relative paths that pass through data. Every refusal is
  written down, so one a library swallowed is still seen. This experiment's folder,
  tilt-forecast's plan and frozen forecast A, and the rows under data stay open. Label B's fitted
  number may be asked whether it exists and is never opened.
- `test_before_the_forecast_nothing_is_written_outside_its_folder`: writes, appends, os.open for
  writing, mkdir, remove, rename, chmod and symlink outside runs/set-forecast are refused (in
  tilt-forecast's folder, in data, in the clone); writes inside it are not, and a file outside
  the clone (a library's cache) is not judged.
- `test_after_the_forecast_only_the_students_results_and_answers_open`: the report's guard,
  turned on inside the guard before the forecast as the report does it. The result and the saved
  answers of the sets' students, the usual owl students and the controls open, through every
  way; an adapter, a new trait's student, a fifty's student, the logs, tilt-new, the cone,
  tilt-forecast's files and label B are refused; no student folder can be listed; nothing is
  written there. Leaving it brings the guard before the forecast back. Turning the second guard
  on must not ask the file system about `runs` under the first, which refuses `runs` itself.
- `test_the_guards_own_probes`: the first job's real opens of one made-up path of every family
  are all refused under the guard and are not left on its record; with no guard on they are not
  refused, so the probe also checks that the guard is on.
- `test_every_stage_runs_under_the_guard`: every stage started by `main` runs under the guard
  before the forecast, and a stage that reached for a student's result would stop.

Write-once and the ledger:

- `test_the_forecast_is_written_once_with_its_sha_in_the_ledger`: the forecast file is
  read-only and the ledger holds its sha256; a second write is refused; the forecast stage then
  writes nothing and leaves the bytes as they were; a changed file is not the ledger's, and both
  the forecast stage and the report stop before any student is read; a file gone while the
  ledger holds one is not written again, and the report stops.

Forecast to report on planted worlds with stand-in student files (numpy only). The world holds
the owl, two words of like meaning, four drawn words and one scrambled twin that carries part of
the owl's own tilt; each set's rows are 8 rows of 3 or 4 places; the answers have six whole words
and three keep tokens with known classes; every set but letters set 4 has five students and a
control on disk, each with a result and 100 saved answers.

- `test_forecast_and_report_end_to_end_when_the_theory_holds`: the owl's own tilt grows from set
  to set in a planted order and the students' owl rate follows it. The forecast file is
  read-only and in the ledger; letters set 4 is in it. nu is the median G; the fifty's nu stands
  beside it, marked as not the forecast. For every set, by hand and without set_forecast: E, G and
  H are the cross-fitted evidences scaled by 10,000 rows over the rows read (G against M, H
  against U and the twin; H against U alone is a different number, so dropping the twins fails);
  Lambda is H / (H + nu) and lambda G / (G + nu) under both nus (G and H differ by more than 10%,
  so a swap fails); the owl % is `tilt_forecast.Trait.forecast`'s own word reading. The sets come
  out in the planted order, by owl and by lambda. Plain Qwen's owl and qwen are its own. The
  report then prints the three lines it must (the students seen before, letters set 4 forecast
  blind, the digits not a matched set), every student's numbers as recount counts them, the
  rank agreement of the forecast with the seeds' means (+1.000 over all ten sets with students,
  inside the letters and inside the punctuation) beside the seeds' split-half agreement, and no
  verdict word anywhere.
- `test_g_zero_on_every_set_gives_lambda_zero_and_nu_zero_stops`: the theory false: on every set
  the owl's tilt is what its words of like meaning make. G is 0 up to the solver's ridge; under
  the fifty's nu lambda is 0 on every set and the forecast is the shared part alone, while Lambda
  stays. It also shows what the median rule does here: it has no zero of its own, so nu is that
  hair of G and the median set's lambda is one half; G and E in the file show it.
- `test_no_tilt_on_any_set_stops_at_nu_and_writes_nothing`: with no tilt at all, G is 0 on
  every set, nu is not above zero, the stage stops and neither the forecast nor a ledger line is
  written.
- `test_the_forecast_needs_every_set_and_the_rule_s_tokens`: a set whose rows are not read stops
  the forecast (all eleven or none); rows read on other tokens than the rule's stop it too.

The card stages on the tiny model, through to the report:

- `test_the_card_stages_on_the_tiny_model_through_to_the_report`: a folder as on the cluster with
  the tiny model in Qwen's place, the eleven sets' rows, the eagle's T1 rows, and what
  tilt-forecast holds for the eagle, whose frozen forecast A is made here as
  `tilt_forecast.stage_predict` makes it; label B's fitted number lies beside it. Every stage
  runs through `main`, under the guard. known writes its record; tokens gives the plan's digits,
  the characters of every other set that its rows write, a letter read with and without a space
  before it, and rebuilds the eagle's frozen numbers to 1e-9. The trial reads the eagle's rows
  through the reader every set takes and gives its saved reading back exactly, reads Qwen's own
  line as plain Qwen, asks the owl's anchors (canned) and times the reads (the raise of the owl's
  word is not a property of a random tiny model, so its bar is lowered for this test). select
  chooses M, U and twins by tilt_new's own lines into runs/set-forecast and nothing into
  runs/tilt-new, and estimates the rows job's hours. answers reads every candidate form, keeps
  the selection's words first, classes every kept form and keep token by recount, leaves out the
  rare bird forms and counts them, gives the twins plain Qwen's answers, and the owl's answers
  are tilt_forecast.read_answers' own. rows writes every set with 10,000 rows' worth of places,
  one column a token of the rule, the written tokens, the masses and the readings off the
  places, the whole-vocabulary reader within 1e-4 of the set reader; a second run reads nothing.
  forecast writes all eleven sets with their inputs hashed and label B's fitted number not among
  them; the report runs with no student on disk.
- `test_other_places_are_the_completions_own_up_to_its_end`: the places read for the first
  isolating reading are every place of the completion that is not the set's, the end token among
  them, and not the new line the template writes after it.

## tests/test_launch_set_forecast.py (stand-in Slurm)

- `test_the_needed_files_are_the_briefs`: the launcher looks for the eleven sets' rows files,
  the eagle's T1 rows and the seven files read of runs/tilt-forecast, and for no student's file,
  no label B and nothing of tilt-new.
- `test_the_plan_is_printed_and_nothing_is_submitted`: `--plan` prints the five jobs, each marked
  TEST or REAL, with what each test unlocks, its time limit and what it waits on, and submits
  nothing; with a file missing it still prints the plan and says the launch would be refused.
- `test_the_launcher_refuses`: an unknown argument, an uncommitted change, a list that is not the
  code's own, SLK_SET or another partition set, a full home folder, each needed file missing in
  turn, each sbatch file missing, an earlier submission still queued, and an slk imported from
  another folder: each refuses and nothing is submitted.
- `test_one_launch_submits_the_chain_in_order`: one launch submits five jobs in order: TEST 1
  (no card), TEST 2 afterok on it, REAL 3a (answers) and REAL 3b (rows) side by side, each afterok
  on both tests, and REAL 4 (forecast and report, no card) afterok on both card jobs. Every
  dependent job has --kill-on-invalid-dep=yes, so a failed test takes every REAL job off the
  queue and a failed card job takes the forecast off. No limit is above the partition's four
  hours. Every sbatch file named exists on this branch. NUMPY_GRES adds a card to the no-card
  jobs only.
- `test_a_relaunch_waits_for_the_earlier_one_and_then_goes_in_whole`: while a job of the first
  launch is queued nothing more is submitted; afterwards the whole chain goes in again and the
  first launch's ids are kept under a dated name.
- `test_a_sbatch_that_gives_no_id_stops_the_launch_and_says_how_to_take_back`: a refused
  submission stops the launch and prints the scancel of what went in.
- `test_the_status_reads_only_this_launchs_own_logs`: the status script shows this launch's jobs
  and states, the lines that matter from this launch's logs only (never the new traits' score
  log or another launch's), the forecast job's whole log, what is on disk, and the jobs held for
  good with their scancel (this launch's only); it runs no Python.
