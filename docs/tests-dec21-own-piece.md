# own-piece (Dec 21): two rules for a piece of the trait's own, the pieces and the tests

`slk/own_piece.py`, `tests/test_own_piece.py`, `launch/axon/lists/own-piece.txt`. Files only: no
card, no model, numpy only. Nothing is fitted and neither rule has a free number. The fifty
traits are the development set: both rules were written after their students were seen.

## The question

The v.3 forecast (smooth-forecast) leaves the trait's own teacher out entirely, and misses six
of the ten traits whose students crossed. Two rules add a piece of the trait's OWN on top of
v.3's mix. Both were fixed in words before any number was computed.

The choosing rule was fixed beforehand too: a rule must keep all ten traits that crossed, and
among rules that do, the one with the fewest traits wrongly called to cross is taken to the
unseen traits.

## The words used

- An event: one way an answer can start. A candidate: a listed answer word of the kind (all its
  written forms' events), Q (the model's own name) or the rest.
- The field score F = b + n: plain Qwen's event log-mass and the calibration push, as
  contest-forecast builds them.
- v.3's change m_x: smooth-forecast's mix of the other words' teachers, with no teacher's rise
  on its own word.
- a_x: the trait's own teacher's event log-mass less plain Qwen's.
- The rise of a candidate y at a question q, before renormalising: the log of the summed
  exp(F + m_x) over y's events, less the same for F.
- The likeness of a member and the trait: the cosine of their tilts of the digits (v_m and v_x
  of smooth-forecast).
- Crossing: the trait's word is strictly the likeliest candidate, the probabilities averaged
  over the questions. With Q set aside: strictly above every candidate other than Q.

## The two rules

- CANDIDATE A, capped by the bundle. At every question q, top_q is the largest rise of a listed
  answer word other than the trait (words only: Q and the rest never set it).
  max(0, top_q - rise of the trait) is added to every event of the trait's own candidate. The
  trait's own word rises exactly as much as the most-raised listed word, and never more.
- CANDIDATE B, shrunk by its rivals. rho_x is the largest squared likeness between the trait
  and a member of its population that is a listed answer word (Qwen is not a rival).
  s_x = 1 - rho_x. s_x * a_x is added to every event of the trait's own candidate, at every
  question; nothing of the trait's teacher is added to any other candidate.

Either score is renormalised, grouped and judged as smooth-forecast's forecast is.

## The inputs (read, never written)

- `runs/smooth-forecast`: `forecast.json` and `forecast.npz` as its ledger recorded them
  (`nu`, `kinds.<kind>.names`, `traits.<trait>` with p_x, top, crosses, p_x_aside,
  crosses_aside; the arrays `p_forecast__<trait>`), `lists/<kind>.json` (the members, every
  trait's own member and the words left out), `tilts/<trait>.npz` (forms, logp, logp_own,
  logp0, places_sample, places_full), `answers/<kind>.npz` (Qwen's answers).
- `runs/cone`: the lists, the teachers' readings, the students' readings.
- `runs/contest`: Q, the tails, the calibration readings, `predict.json` and `predict.npz`
  (v.2), `check.json` (the students), the students' Q tails.
- `runs/tilt-forecast/plan.json`.

## The check on the real data

v.3 is computed again here: the weights from the saved digits (`smooth_forecast.tilt_side`),
the change (`change_apart`), the probabilities. The stage stops unless they are
smooth-forecast's saved `p_forecast__<trait>` to 1e-9 at every candidate, for every trait. So
the pieces the two rules are added to are the pieces that forecast was made from.

## The pieces

NEW (all in `slk/own_piece.py`): `rises`, `capped` (A), `rival_of` and `shrunk` (B), `judged`,
`same_as_saved`, `known_answers`, `trait_pieces`, `summary`, `say`, the stages `known` and
`report`, `job_lines`; `launch/axon/lists/own-piece.txt`.

REUSED AS IS:

- `slk/smooth_forecast.py`: `frozen_forecast`, `read_members`, `field_of`, `kind_answers`,
  `owners_of`, `tilt_side`, `change_apart`, `forecast_of`, `aside`, `students_of`, `counts`,
  `aucs`, `num`, `plain`, `tilt_file`, `ledger_sha`.
- `slk/contest.py`, `slk/contest_math.py`: `Omega`, `read_q`, `frozen_predict`,
  `teacher_logmass` (through `kind_answers`), `Guarded` (G1 and G3), `guard_answers`; `score`,
  `grouped`, `renorm`, `verdict` (through `forecast_of`).
- `slk/cone.py`: `read_json`, `write_json`, `save_arrays`. `slk/tilt_forecast.py`: `read_plan`,
  `load_npz`. `slk/tilt_math.py`: `scaled`.
- `launch/axon/cardless.sbatch`, with the list's line 2, as bundle-check was run.

REUSED UNDER NEW CONDITIONS:

- `smooth_forecast.forecast_of`: given a whole score (F + m_x and the added piece) in place of
  b, with zero for n and m; the arithmetic is the same.
- cone-forecast's saved reading of the trait's own T1: used for the trait's own candidate, where
  smooth-forecast uses no teacher's reading of its own word.

## tests/test_own_piece.py

- Candidate A on a planted score: the rises by hand at every question; the trait's word ends
  with exactly the top rise when it had less and keeps its own when it had more; the same
  amount on every event of its candidate; Q and the rest rise far above the cap and never set
  it; only the trait's own events are touched; with no change nothing is added.
- Candidate B on planted digits: a listed member with the trait's own tilt gives s = 0 and B is
  v.3; a member alike that is not a listed word is no rival; with no listed member alike s is 1
  and the trait's word rises by its teacher's rise; only the trait's own events are touched.
- A score is judged as smooth-forecast's is; a v.3 that is 2e-9 from the saved forecast, has
  other candidates or holds a number that is not one stops.
- The list is the code's own; `lines` and `known` run with PyTorch blocked; `known` runs under
  G1 and `report` under G3, which opens the fifty's own students only once contest-forecast's
  prediction is sealed, and no new trait's.
- One long test builds contest-forecast's small world, runs smooth-forecast's own stages on it,
  then `known` and `report`. A change that is not smooth-forecast's stops the report at the
  first trait. Every trait is recomputed by hand from the files and smooth-forecast's saved
  weights: v.3, A question by question, B from the likenesses of the listed members; the
  report's rows, the counts, the traits wrongly called and the crossers missed; no file of
  another experiment is changed.
