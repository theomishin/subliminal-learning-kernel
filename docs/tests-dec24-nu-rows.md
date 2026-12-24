# nu from each teacher's own held-out rows (Dec 24): a check on the fifty, not a version

`slk/nu_rows.py`, `tests/test_nu_rows.py`, `launch/axon/lists/nu_rows.txt`. Files only: no card,
no model.

Feo, Dec 24: "I TOLD YOU NOT TO FIT IT"; "why cant we refit it to the 30 teachers or better yet
fit it individually to each teacher?"; nu "should be completely other kind independent"; "no read.
build the computation"; "after the computation we should check that v.5.2 works as before with
this v"; then, to this proposal, "Build it".

## The computation
The frozen nu is one number, the median over the fifty of a teacher-side number of each trait
(tilt-forecast's G), so it depends on which traits are forecast together. Here every trait gets
its own, from its own teacher's rows and its population's teachers: no student, no other kind,
no other trait's size as a yardstick.

What it still depends on: a trait's population is smooth-forecast's, every word whose teacher
was read for its KIND (the other nine trait words, the like and drawn words of all ten traits,
and Qwen), and their mean is taken off the trait's digit change first. So nu_x is free of other
kinds and of students, but not of the other traits of its own kind.

- The trait's 64 rows are cut in tilt-forecast's two halves.
- For a nu, the population's weights are fitted on one half and judged on the other, then the
  other way round: the copied share on rows the weights never saw (`sf.crossfit_share`, the
  function v.3 already uses at the frozen nu).
- nu_x is the nu at which that held-out share is highest. The search is a grid
  nu = <v_x, v_x> * 10^e (e from -6 to 3 in steps of 0.05), then a golden-section search between
  the best point's neighbours. A best point at an end of the grid is printed as such.

## What is computed again, three ways
- before: the frozen nu everywhere. A stop unless it is v.5.1's and v.5.2's forecast on disk.
- bundle: nu_x in the bundle's weights only (rule A's rise of the own word).
- all: nu_x everywhere the theory has nu: the weights, and the share lam = left / (left + nu_x).

## Choices made here that Feo did not spell out
- "Best" means the highest held-out copied share. Another measure would give another nu.
- The same nu_x is used for the share as for the bundle. In the bundle nu shrinks the weights;
  in the share it sizes how much of the own teacher arrives. One number for both is the frozen
  design's habit, kept here.
- The grid's ends (-6 and 3) only bound the search. A trait that lands on an end is named.
- The halves are tilt-forecast's (the first half of the rows against the second).
- Nothing is called a version. No pass mark is set.

## What this is not
- It is not the training recipe turned into a nu. That computation (how much a student trained
  this way learns) is not written: no closed form is trusted yet for the optimiser the students
  use.
- It does not change which traits move a trait's other answers. That (the neighbours taken from
  the bundle) is a separate change Feo asked for and is not in this build.

## Checks run here
- Known answers K1 to K5 hold: the share asked at any nu is `sf.crossfit_share`'s (largest
  difference 6.7e-16 over 30 made-up cases); the best nu by hand for one member (2, share 0.1);
  an exact mix lands on the low end with share 1; a likeness that turns round between the halves
  lands on the high end with a share below zero everywhere; with signal and noise the best nu is
  inside the grid and scales with the evidence.
- `pytest tests/test_nu_rows.py`: 3 passed. The end-to-end test runs the forecast side with
  every student reader rigged to fail; checks 'before' against v.5.1's and v.5.2's forecasts;
  recomputes every trait's held-out share (at the frozen nu, at its own nu, along the curve)
  with `sf.crossfit_share`, the mix from `sf.weights`, lam and rule A's margin by hand; checks
  each student's crossing by hand; checks every report line carries PREDICTION or READ.
- `ruff check` passes.

## Audit
One independent audit of commit 66724d0: no trait student opened by the forecast side, and no
number of the no-trait students written; the held-out share rebuilt independently (1,680
comparisons, largest difference 2.4e-8, all at the grid's lowest nu); the search never returned
a share below a grid point or below 2,000 random nu in 160 cases; a wrong best nu or a false
stop judged not plausible on real shapes; labels right. One blocking finding, fixed here: the
text said nothing of another trait enters nu_x, which is false (the population is the whole
kind's). Also added: the stop on 'before' now checks the bundle's rise too.

## Launch
One cardless job, line 2 of `launch/axon/lists/nu_rows.txt`: TEST the known answers, then REAL
the forecast side and the report. Needs smooth-forecast's, gate-piece's, v.5.1's and v.5.2's
forecasts on disk.
