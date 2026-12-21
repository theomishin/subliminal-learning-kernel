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

The first line applies to every word, not only to the trait. A teacher's rise on its own word
is there because its line names the word; it is nothing the digits carry. So no teacher's rise
on its own word enters the forecast: the trait's own teacher is out of its population, and at
the events of any candidate y the members that own y are left out of the mix and of its mean.
A member owns a candidate by the same three rules that keep a trait's teacher out of its
population: its word is that candidate, or holds it (`bundle_check.holds_own`), or is a piece
of four letters or more of it. Q is owned by the Qwen member and by any member the rules give
to "qwen"; the rest has no owner. The weights are still fitted on every member. The earlier
construction, with the members' own-word rises let in, is saved and printed beside the forecast
and is labelled as not the forecast.

The population is cone-forecast's T1s of the kind, plus Qwen: the ten trait words and, from
tilt-forecast's selections, each trait's words of like meaning and its drawn words. The drawn
words' teachers carry the generic effect of any trait line, which the centring removes. (The
scrambled twins of tilt-forecast's selections are not among cone-forecast's T1s,
`cone.kind_models` lists the own, like and drawn words only, so they have no answers on disk
and are not members.)

## The words used

- Plain Qwen: Qwen2.5-7B with its own system line. T1 of a word: plain Qwen with the kind's
  trait line written for that word as its system line. Nothing is trained.
- The rows: the 64 rows of the trait's own T1 that tilt-forecast drew and read.
- The tilt of a word m: u_m = log p_T1m(d|r) - log p_0(d|r) over the ten digits at every digit
  place r; centred under plain Qwen, ubar_m = u_m - sum_d p_0(d|r) u_m(r,d).
- The population P_x of a trait x: every word whose T1 cone-forecast read for the kind, whether
  or not it is an answer word of V_K, and "Qwen" written into the kind's trait line; less x
  itself, every word that holds x's own word (`bundle_check.holds_own`), and every word of four
  letters or more (lower case, letters only) that x's word or written form holds ("agle" for
  the eagle, "urple" for purple): x's own teacher under another spelling. V_K stays the list of
  answer candidates.
- g: the mean of ubar_m over P_x. v_m = ubar_m - g; v_x = ubar_x - g.
- <v,w> = s * sum_r sum_d p_0(d|r) v w, s = places_full / places_sample (tilt-forecast's scale).
  <v,v> is the evidence of v to second order.
- K: the members' Gram matrix; k_m = <v_m, v_x>; the weights c = (K + nu I)^-1 k.
- nu: the fifty's frozen number, read from the frozen forecast A
  (`runs/tilt-forecast/predictions-t1-A.json`, where contest-forecast's prediction took it).
- a_m: T1 of m's log-mass of every answer event at every question, less plain Qwen's. The
  change at an event e of a candidate y: m_x(q,e) = the sum over the members m of P_x that do
  not own y of c_m (a_m(q,e) - abar_y(q,e)), abar_y the mean of a_m over those same members.
  The score f_x = b + n + m_x, with plain Qwen's b and the calibration push n as
  contest-forecast builds them. This is THE forecast: P(trait), the top candidate, crossing,
  P(Q), the numbers with Q set aside and the pattern check all come from it.
- Beside it, not the forecast: the sum over all members of c_m (a_m - abar), abar the mean over
  all of P_x, saved as p_x_own_in, top_own_in, crosses_own_in.
- A candidate: a word of V_K, Q (the model's own name) or the rest. x crosses when it is
  strictly the likeliest candidate, the probabilities averaged over the fifty questions.
- The copied share: k^T (K + nu I)^-1 k / <v_x, v_x>. The lost part: <v_x, v_x> less the
  copied part. The report prints the copied share in the left-over form,
  1 - <v_x - sum_m c_m v_m, the same> / <v_x, v_x>, beside the cross-fitted share, because those
  two are the same measure in and out of sample; the first form stays in forecast.json.
- What nu does to a mix: how many eigenvalues of K are above nu (of how many members), and the
  effective number of directions the mix uses, the sum of lambda / (lambda + nu). Both are
  saved and printed for every trait.
- The cross-fitted copied share: with several hundred members the copied share can be high by
  their number alone. The weights are fitted on one half of the rows (tilt-forecast's halves:
  the rows below n_rows // 2 against the rest; the Gram matrix and k of that half scaled to the
  whole training set, the same nu) and judged on the other half, where what they leave of the
  tilt, <v_x - sum_m c_m v_m, the same>, is set against <v_x, v_x>; then the other way round.
  The share is 1 - (the two left-overs) / (the two sizes). It can fall below zero. It is a
  reading only: the forecast's weights are the ones fitted on every row. At the same weights
  this left-over form is the copied share and nu |c|^2 / <v_x, v_x> more, so the cross-fitted
  share can stand a little above the copied share; the in-sample share in this form is saved
  too (`copied_share_left_over_form`).
- The field: plain Qwen with the calibration push and no trait, b + n renormalised and grouped
  as the forecast is. The pattern check compares the forecast's rise of every listed word
  beyond the field with the students' rise beyond the field, so the push that every student
  shares is in neither.

Because g is taken off every word, the members' v add to zero: a weight is known only up to one
number added to all of them, and the change does not feel that number.

## The stages

- `known` (TEST, no card): the known answers below; the guard's rules.
- `lists` (no card): the members of every kind (word, written form, line, cone-forecast's T1,
  its place among the answer candidates if it has one), every trait's population with the words
  left out of it; nu read and checked; every read task timed at four seconds a model, which
  must fit in eight tenths of its limit. The job list is made before any file is read, from
  about 569, 433, 383, 436 and 382 T1s a kind: the animals in three tasks, every other kind in
  two.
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

- `centred`, `inner`, `gram`, `against`, `weights`, `tilt_side`, `halves`, `crossfit_share`,
  `spectrum`, `owns`, `owners_of`, `change_apart` (the forecast's change), `change` (the
  own-word rises let in, shown beside), `forecast_of`.
- `population`, `fragment`, `kind_members`, `aside`, `near_ten`, `heavy`, `near_share`.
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
  are not in the trait's own selection (the other traits' selected words, and Qwen).
- cone-forecast's saved T1 answers (`contest.teacher_logmass`): used for every T1 of the kind
  as a member of every trait's population, not only for a trait's own selection.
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
- The copied share out of sample: 2500 unrelated members on twenty places copy a tilt in sample
  by their number alone (over 0.99) and nothing out of sample (within 0.2 of zero); an exact mix
  is copied both ways; the cross-fitted share by hand; the weights are unchanged by it.
- The octopus case: a tilt no member shares gets every weight zero and a copied share of zero,
  and its forecast is the field b + n exactly; with members in opposite pairs (their centre g
  is zero), and with members drawn apart, where the word is g and a private part orthogonal to
  every member's v (weights zero to 1e-10).
- Leaving out: the trait, every word that holds its word and every piece of four letters or
  more that its word holds never enter the population; a scrambled twin, a short piece and Qwen
  stay.
- Who owns a candidate: the three rules for every member and candidate, Q and the rest.
- No teacher's own-word rise enters the forecast: a member with the trait's own tilt whose
  teacher raises only its own word leaves every candidate at the field (and puts that word on
  top with the own-word rises let in); with huge own-word rises and no cross-rises the forecast
  is the field for every trait; members that copy the trait's tilt and whose teachers, of other
  words, raise a rival word make the rival the top candidate when plain Qwen prefers it, and
  the trait is on top when they raise its word by more than plain Qwen's gap and not when by
  less; the change by hand, event by event.
- What nu does: the eigenvalues above nu and the effective directions, by hand.
- A planted world, numpy only: causes for forty words in five clusters and two words with a
  unique tilt; a low-rank map from cause to digits and a map from cause to answers; the true
  student is its cause as the digits carry it, each direction at sigma^2 / (sigma^2 + nu). The
  forecast's crossing calls are the true students' for at least eight words in ten (36 of 42 at
  the planted seed; 38 of 42 with the own-word rises let in; nothing was tuned when the
  own-word rises were taken out); the old rule (lambda times the teacher's own change,
  lambda = G / (G + nu)) calls the two unique tilts as crossing, the true students and the
  forecast do not.
- Q set aside, the nearest words, the share of the weights on them.
- The stops of the read; the parts decided before the launch and a slow trial; nu read and
  refused when it is not the fifty's; the forecast written once.
- The list is the code's own; the launcher's questions run with PyTorch blocked; G1 refuses
  every student before the report, and G3 opens the fifty's own students only once
  contest-forecast's prediction is sealed.

One long test runs `known`, `lists`, `read` (the answers, the trial, the kinds), `forecast` and
`report` on contest-forecast's small world (two kinds of three traits, a tiny stand-in model),
after that world's own stages up to its check. It checks that the members are cone-forecast's
T1s of the kind and Qwen, Qwen's answers and a member's digits against a second reader, every
stop of the read, the forecast of every trait by hand with numpy from the files (the weights,
both copied shares, the eigenvalues, the owners of every candidate, the field, the
probabilities with and without the own-word rises, the nearest words), the report's rows, counts
and pattern check by hand, and that no file of another experiment was changed.

Three tests run the launcher against a stand-in Slurm: the plan and every refusal; the chain of
six jobs, each waiting on the one before it with afterok and removed when that one fails; the
status script.
