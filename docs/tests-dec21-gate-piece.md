# gate-piece (Dec 21): the v.4 candidate on the fifty, the pieces and the tests

`slk/gate_piece.py`, `tests/test_gate_piece.py`, `launch/axon/lists/gate-piece.txt`. Files only:
no card, no model, numpy only. Nothing is fitted and there is no free number. The fifty traits
are the development set: this candidate was written after their students were seen.

## The question

v.3 (smooth-forecast) leaves the trait's own teacher out entirely and misses six of the ten
traits whose students crossed. v.2 (contest-forecast) lets the trait's own teacher in at full and
over-calls. Does v.3 with a gate and a sized piece of the trait's own call the fifty better than
either, and at which of its three steps does each wrong call go wrong?

## The three steps

- STEP 1, THE GATE ("no bundle, no crossing"). A trait has a bundle when its LIKE words copy its
  digits on held-out rows better than the same number of DRAWN unrelated words do. Gate shut:
  the forecast is v.3's, unchanged.
- STEP 2, THE OWN PIECE. The part of the trait's digits that v.3's whole population fails to
  copy on held-out rows is learned in the share lam = left / (left + nu): v.2's sizing, the
  frozen nu.
- STEP 3, THE ARITHMETIC. The trait's own word rises by a blend of the mix's rise and its own
  teacher's rise at that share. No other candidate is touched.

## The words used

Own-piece's and smooth-forecast's words (`docs/tests-dec21-own-piece.md`,
`docs/tests-dec20-smooth-forecast.md`): event, candidate, the field score F, v.3's change m_x,
the own teacher's change a_x, the rise of a candidate, the population, v_m, v_x, <v, w>, nu,
crossing, Q set aside. New here:

- The like words and the drawn words of a trait: tilt-forecast's frozen selection
  (`runs/tilt-forecast/select/<trait>.json`, roles `M` and `U`, indices into its `forms`), each
  found in the trait's population by written form. A word that is not in the population (left
  out as holding the trait's word, or a piece of it) is dropped. The drawn words keep the
  draw's order.
- The cross-fitted copied share of a set of members (`smooth_forecast.crossfit_share` on those
  members alone): their weights are fitted on one half of the rows and what they leave of v_x is
  judged on the other half, then the other way round. v_m and v_x have the whole population's
  mean taken off, as `smooth_forecast.tilt_side` takes it off; a subset is not centred again.
- The gate: the like words read are the ten likeliest in the population (tilt-forecast's
  selection holds up to 32, the likeliest first; fewer are read when the trait has fewer), and n
  is their number. A trait with no like word in its population has no bundle: its gate is shut
  and no share is read. The drawn words in the population
  are cut, in order, into consecutive groups of n; what is left over is dropped. Open when the
  like words' share is above the mean of the drawn groups' shares. Beside it, readings only:
  whether it is above every drawn group's (`beats_all`), and whether v.2's G < H_large.
- left = <v_x, v_x> (1 - the whole population's cross-fitted share, kept inside 0 to 1);
  lam = left / (left + nu).
- The blend: on the events of the trait's own candidate only, F + (1 - lam) m_x + lam a_x.
- The needed share, a READING that is never part of a forecast: the lam in [0, 1] at which the
  blend's P(trait) is the students' own. "below": v.3's mix alone already gives more than the
  students show (0). "above": the own teacher at full gives less (1). Otherwise "inside".

## The four forecasts

v.2 (contest-forecast's saved prediction), v.3 (smooth-forecast's saved forecast), "no gate"
(P: v.3 with the own piece on every trait) and v.4 (G: the own piece when the gate is open, v.3
when it is shut). In the summary only: v.2 through the gate (v.2's call when the gate is open,
no when it is shut).

## The measure

For each forecast: whether it calls the same crossing as the students, for how many of the
fifty, how many of the ten that crossed it calls to cross and how many of the forty that did
not it calls not to, with the lists of traits wrongly called and crossers missed; as read and
with Q set aside. How often a trait that crossed has a higher P(trait) than one that did not.
Numbers only: there is no bar.

## The assumptions, and the reading that isolates each

- A1. A trait whose like words copy its digits no better than unrelated words has no bundle, and
  its students do not cross. Isolated by: THE GATE ALONE (of the ten that crossed how many are
  open, of the forty that did not how many are shut; the same with `beats_all` and with
  G < H_large).
- A2. The student learns the un-copied part of the digits in the share left / (left + nu).
  Isolated by: THE SIZING (the rank agreement of lam with the needed share over the traits whose
  gate is open).
- A3. What the un-copied part carries to the answers is the own teacher's rise on its own word,
  and nothing else. Isolated by: the needed share's status (a trait "above" needs more than its
  own teacher gives; a trait "below" is over-forecast by v.3's mix alone).
- A4 (v.3's). The copied part reaches the answers as the other words' teachers' answers do.
  Isolated by: the traits with the gate shut, where v.4 is v.3.

The last section of the report, WHERE EACH WRONG CALL OF v.4 WENT WRONG, names a step for every
trait v.4 calls differently from its students, by these rules only: a crosser with the gate shut
is step 1; a crosser with the gate open is step 2 (the own piece is too small) when its needed
share is inside or above and larger than lam, else step 3 (a rival stays above it); a
non-crosser called to cross that v.3 already called is v.3's own call; any other is step 2 (the
own piece lifted it).

Claude's guess before the run (not a bar): the gate opens for colours and cities, is uncertain
for animals, shuts octopus and most words; v.4 regains yellow, green and rome; red, panda and
penguin are in doubt.

## The stages

- `known` (guard G1): the known answers of the new functions and the guards' own.
- `forecast` (guard G1, no student path may be opened): the three steps and the two new
  forecasts for the fifty. Writes `runs/gate-piece/forecast.npz` (`p_P__<trait>`,
  `p_G__<trait>`) and `runs/gate-piece/forecast.json` (per trait every number of the three
  steps that is not the students'; nu; the commit; the sha256 of the arrays). With both files
  on disk and the arrays the ones the record names, it says so and does nothing; with arrays
  that are not, or one file alone, it stops.
- `report` (guard G3, as own-piece's report): reads the forecast (a stop unless the arrays are
  the ones it recorded), opens the students, computes the needed share, prints, and writes
  `runs/gate-piece/report.json`.

## The inputs (read, never written)

Own-piece's inputs, and `runs/tilt-forecast/select/<trait>.json` with tilt-forecast's saved
digits on T1's rows (through `smooth_forecast.saved_digits`), and from `runs/contest/predict.json`
`traits.<trait>.G`, `.H_large` and `.small`. From smooth-forecast's forecast also
`traits.<trait>.bundle` (the heaviest members of the mix) and the array `p_field__<kind>`.

## The check on the real data

v.3 is computed again in both stages, as own-piece computes it, and the stage stops unless it is
smooth-forecast's saved `p_forecast__<trait>` to 1e-9 at every candidate, for every trait.

A stage also stops when a trait has fewer drawn words in its population than like words read
(ten at most against 32 drawn, so three groups), or when its cross-fitted share is not a number.

## The pieces

NEW (all in `slk/gate_piece.py`): `like_and_drawn`, `gate`, `left_over`, `blended`,
`needed_share`, `went_wrong`; around them `on_disk` and `write_forecast` (the forecast's two
files), `known_answers`, `kinds_of`, `pieces_of`, `trait_forecast`, `tally`, `summary`, `say`,
`counted`, the stages `known`, `forecast` and `report`, `job_lines`;
`launch/axon/lists/gate-piece.txt`.

REUSED AS IS:

- `slk/own_piece.py`: `judged`, `same_as_saved`, `rises`, `stop`, `SAME_BAR`.
- `slk/smooth_forecast.py`: `saved_digits`, `centred`, `halves`, `crossfit_share`, `tilt_side`,
  `change_apart`, `frozen_forecast`, `read_members`, `field_of`, `kind_answers`, `owners_of`,
  `tilt_file`, `students_of`, `aside`, `counts`, `aucs`, `num`, `bundle_text`, `plain`,
  `ledger_sha`; in the known answers `planted_tilts`.
- `slk/contest.py`, `slk/contest_math.py`: `Omega`, `read_q`, `frozen_predict`, `Guarded` (G1
  and G3), `guard_answers`, `commit`; `score`.
- `slk/cone.py`: `read_json`, `write_json`, `save_arrays`. `slk/tilt_forecast.py`: `read_plan`,
  `load_npz`, `sha256_of`. `slk/tilt_math.py`: `scaled`, `share`, `spearman`, `renormalise`.
- `launch/axon/cardless.sbatch`, with the list's line 2, as own-piece was run.

REUSED UNDER NEW CONDITIONS:

- `smooth_forecast.crossfit_share`: given a few members of the population (the like words, a
  group of drawn words) in place of the whole population. Checked by hand on planted tilts.
- `tilt_math.share`: given the left-over evidence of step 2 in place of v.2's G.

## tests/test_gate_piece.py

- The gate on planted tilts: like words that are the trait's directions against drawn noise
  open it, with a share near 1 above every drawn group; noise against a drawn group that is the
  directions shuts it; a share above the drawn mean and under the drawn maximum opens the gate
  and does not beat all; the drawn words are cut in order into disjoint groups and the remainder
  dropped; fewer drawn than like words stops. The share of a subset of members by hand with
  plain numpy at three values of nu.
- The left-over: a share of 1 leaves nothing and lam is 0; a share of 0 leaves the whole
  evidence; a share outside 0 to 1 is kept inside; values by hand; a share that is not a number
  stops.
- The blend: lam 0 is v.3's score exactly; lam 1 puts the own teacher's change on its own
  word's events; lam 0.25 by hand; no other event moves; the rise of a trait of one event is
  (1 - lam) m + lam a_x; a planted score whose call changes with lam.
- The needed share: a planted lam comes back to 1e-5; a target outside the two ends is below
  or above; the two ends are judged, never assumed.
- The like and the drawn words by written form; where a wrong call went wrong, rule by rule;
  the forecast's two files.
- The list is the code's own; `lines` and `known` run with PyTorch blocked; `known` and
  `forecast` run under G1 and `report` under G3.
- One long test builds contest-forecast's small world, runs smooth-forecast's own stages on it,
  then `known`, `forecast` and `report`. A change that is not smooth-forecast's stops the
  forecast at the first trait. The forecast runs under G1 with every student on disk and does
  not read contest-forecast's check; a second run changes nothing. Every trait is recomputed by
  hand from the files: the shares with plain numpy, the gate, the left-over and lam, the blend,
  the two forecasts (a trait with the gate shut has v.3's probabilities to 1e-12), the needed
  share; then the counts and the lists. The forecast is then made again with each trait's like
  words and one group of its drawn words changing places, which puts every gate in its other
  state: the own piece is the same, and v.4 moves between it and v.3's probabilities. Changed
  arrays stop the report. The small world's P(trait) is tiny under every forecast, so a changed
  call is exercised on planted scores only.
