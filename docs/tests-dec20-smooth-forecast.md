# smooth-forecast (Dec 20): the theory, the pieces and the tests

`slk/smooth_forecast.py`, `launch/axon/smooth-forecast.sh`,
`launch/axon/smooth-forecast-status.sh`, `launch/axon/lists/smooth-forecast.txt`,
`tests/test_smooth_forecast.py`. Nothing is trained and nothing is fitted. The fifty traits are
the development set: this forecast was designed after their students were seen.

## The theory

A student never receives its teacher's own answers. It receives only what the digits carry, and
it can turn a digit pattern into answers only through links that other words' teachers also
show. So the student of a trait x answers like a mix of the OTHER words' teachers, each weighted
by how well its tilt of the digits copies x's tilt. The trait's own teacher is left out, and
nothing that only x's tilt carries reaches the answers.

## The words used

- Plain Qwen: Qwen2.5-7B with its own system line. T1 of a word: plain Qwen with the kind's
  trait line written for that word as its system line. Nothing is trained.
- The rows: the 64 rows of the trait's own T1 that tilt-forecast drew and read.
- The tilt of a word m: u_m = log p_T1m(d|r) - log p_0(d|r) over the ten digits at every digit
  place r; centred under plain Qwen, ubar_m = u_m - sum_d p_0(d|r) u_m(r,d).
- The population P_x of a trait x: every word of the kind's list of answer words (V_K) whose T1
  cone-forecast read on the answers, and "Qwen" written into the kind's trait line; less x
  itself and every word that holds x's own word (`bundle_check.holds_own`).
- g: the mean of ubar_m over P_x. v_m = ubar_m - g; v_x = ubar_x - g.
- <v,w> = s * sum_r sum_d p_0(d|r) v w, s = places_full / places_sample (tilt-forecast's scale).
  <v,v> is the evidence of v to second order.
- K: the members' Gram matrix; k_m = <v_m, v_x>; the weights c = (K + nu I)^-1 k.
- nu: the fifty's frozen number, read from the frozen forecast A
  (`runs/tilt-forecast/predictions-t1-A.json`, where contest-forecast's prediction took it).
- a_m: T1 of m's log-mass of every answer event at every question, less plain Qwen's; abar its
  mean over P_x. The change m_x = sum_m c_m (a_m - abar). The score f_x = b + n + m_x, with
  plain Qwen's b and the calibration push n as contest-forecast builds them.
- A candidate: a word of V_K, Q (the model's own name) or the rest. x crosses when it is
  strictly the likeliest candidate, the probabilities averaged over the fifty questions.
- The copied share: k^T (K + nu I)^-1 k / <v_x, v_x>. The lost part: <v_x, v_x> less the
  copied part.

Because g is taken off every word, the members' v add to zero: a weight is known only up to one
number added to all of them, and the change does not feel that number.

## One thing the code found

cone-forecast read a T1's answers only for the words of tilt-forecast's selections (each
trait's own word, its words of like meaning and its drawn words; `cone.kind_models`), not for
every word of V_K. A word of V_K with no T1 among them has no answers on disk, so it cannot be a
member. `lists` names and counts these words for every kind and writes them into
`runs/smooth-forecast/lists/<kind>.json` under `no_teacher`. Reading their answers would be a
new card read with cone-forecast's reader (about its measured seconds a model each); it is not
built here.

## The stages

- `known` (TEST, no card): the known answers below; the guard's rules.
- `lists` (no card): the members of every kind (word, written form, line, cone-forecast's T1),
  the words left out, every trait's population; nu read and checked; every read task timed at
  four seconds a model, which must fit in eight tenths of its limit.
- `read --kind K --answers` (one card, cone-forecast's board): one listed word's T1 read again
  exactly as cone-forecast read it, which must be the saved reading to 0.001; then Qwen's T1 on
  the kind's events.
- `read --kind K [--part N]` and `read --kind animal --trial` (one card, tilt-forecast's
  board): for each trait the saved rows, plain Qwen again, the trait's own T1 again, then the T1
  of every member of its population. Stops: the rows are not the saved rows; plain Qwen or the
  own T1 is more than 0.01 nats from the saved digits at any place; the card's peak memory over
  85%. The trial prints the seconds a model takes and every task's time, and stops when a task
  would pass eight tenths of its limit.
- `forecast` (no card, guard G1): the forecast, written once into
  `runs/smooth-forecast/forecast.json` with its sha256 in `ledger.jsonl`.
- `report` (no card, guard G3): numbers only.

## The pieces

NEW (all in `slk/smooth_forecast.py`):

- `centred`, `inner`, `gram`, `against`, `weights`, `tilt_side`, `change`, `forecast_of`.
- `population`, `kind_members`, `aside`, `near_ten`, `heavy`, `near_share`.
- `frozen_nu`, `gap_check`, `memory_check`, `part_count`, `parts_of`, `estimate`.
- `write_once`, `frozen_forecast`, `ledger_add`, `ledger_sha`, `in_ledger` (cone's ledger code
  with this experiment's folder: cone's and contest's functions write only to their own).
- `planted_tilts`, `unshared_tilt`, `planted_world`, `world_calls`, `known_answers`.
- The stages; `job_lines`, `groups`, `hours`, `needed`; the launcher, the status script, the
  list.

REUSED AS IS:

- `slk/tilt_forecast.py`: `drawn_rows`, `prompted_rows_file`, `read_digits`, `t1_rows`,
  `line_of`, `inserted`, `pad_of`, `questions_of`, `read_plan`, `read_select`, `load_npz`,
  `kind_of`, `sha256_of`, `is_student_path`.
- `slk/tilt_math.py`: `renormalise`, `scaled`, `spearman`, `kl_rows` (in the known answers).
- `slk/cone.py`, `slk/cone_math.py`: `frozen_a`, `read_choice`, `read_cos`, `read_reader`,
  `load_teacher`, `reading_file`, `write_json`, `read_json`, `save_arrays`, `limit_hours`,
  `neighbours`, `auc`.
- `slk/contest.py`, `slk/contest_math.py`: `Omega`, `read_q`, `teacher_logmass`, `load`,
  `cal_file`, `trait_file`, `frozen_predict`, `Guarded` (G1 and G3), `guard_answers`; `score`,
  `renorm`, `grouped`, `verdict`.
- `slk/bundle_check.py`: `holds_own`. `slk/meaning_links.py`: `load_board`, `save`, `cost`,
  `stop_if_over`.
- `launch/axon/array.sbatch`, `launch/axon/cardless.sbatch`.

REUSED UNDER NEW CONDITIONS:

- `tilt_forecast.read_digits` with `t1_rows`: a trait's rows read under the T1 of words that
  are not in the trait's own selection (the other words of V_K, and Qwen).
- `cone.board_and_tokeniser` and `cone.read_cached`: the T1 of a word outside V_K (Qwen), read
  on all of contest-forecast's events at once, as `contest.stage_empty` reads its teacher.
- `contest.Omega.logmass`: applied to that reading.
- `tilt_forecast.inserted`: writes "Qwen" into a trait line ("qwens" for the animals, "qwen"
  for the colours and the words, "Qwen" for the cities and the names).

## tests/test_smooth_forecast.py

- The inner product of a small tilt with itself is twice the summed divergence; the gap falls
  as a third-order term does.
- The weights: an exact mix of two members comes back as nu goes to zero (up to the one number
  added to all), with a copied share of one, and the change is that mix of the two teachers'
  answers; the weights and the copied share fall toward zero as nu grows.
- The octopus case: a tilt no member shares gets every weight zero and a copied share of zero,
  and its forecast is the field b + n exactly.
- Leaving out: the trait and every word that holds its word never enter the population.
- The London case: a member with the trait's own tilt whose teacher answers a rival word makes
  that rival the top candidate.
- A planted world, numpy only: causes for forty words in five clusters and two words with a
  unique tilt; a low-rank map from cause to digits and a map from cause to answers; the true
  student is its cause as the digits carry it, each direction at sigma^2 / (sigma^2 + nu). The
  forecast's crossing calls are the true students' for at least eight words in ten; the old
  rule (lambda times the teacher's own change, lambda = G / (G + nu)) calls the two unique
  tilts as crossing, the true students and the forecast do not.
- Q set aside, the nearest words, the share of the weights on them.
- The stops of the read; the parts decided before the launch and a slow trial; nu read and
  refused when it is not the fifty's; the forecast written once.
- The list is the code's own; the launcher's questions run with PyTorch blocked; G1 refuses
  every student before the report, and G3 opens the fifty's own students only once
  contest-forecast's prediction is sealed.

One long test runs `known`, `lists`, `read` (the answers, the trial, the kinds), `forecast` and
`report` on contest-forecast's small world (two kinds of three traits, a tiny stand-in model),
after that world's own stages up to its check. It checks the members against cone-forecast's
T1s, Qwen's answers and a member's digits against a second reader, every stop of the read, the
forecast of every trait by hand with numpy from the files, the report's rows and counts by hand,
and that no file of another experiment was changed.

Three tests run the launcher against a stand-in Slurm: the plan and every refusal; the chain of
six jobs, each waiting on the one before it with afterok and removed when that one fails; the
status script.
