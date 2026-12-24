# v.5.C (Dec 24): the council's size of transfer, on v.5.1's base and pull

`slk/v5c.py`, `tests/test_v5c.py`, `launch/axon/lists/v5c.txt`. Files only: no card, no model.

Feo, Dec 24: "use council of 5 where 5 agents consult each other and think of ideas"; then
"based on everything previously discussed build the v5.1 prediction and the v5.C (council)
prediction".

## What is a prediction here and what is not
The council's formula: the own word's lift = c x B, B = vxx x like (the size of the trait's
change of the digits x the share of it its like-meaning words reproduce on held-out rows; both
saved by gate-piece, teacher-side), c one rate for every trait.

- B is teacher-side. The rate c is NOT: no teacher file holds it.
- PREDICTION (`forecast`, guard G1, hashed): B, and v.5.1's need and pull. With no rate this is
  an ORDER of the traits. It makes no call of who crosses.
- READ (`report`, guard G3): the rate, taken from students as the median of [the students' own
  lift / B]. Two rates: a kind's from the students of the other four kinds; and all fifty's.
  Every call made with a rate is a READ, and is printed as one.
- The rate over all fifty is written once to `runs/v5c/rate.json` and never refitted: it is what
  a later prediction of traits no student has learned would use.

## The rule
v.5's, on v.5.1's teacher-side pieces: base = plain Qwen's answers; pull = the mean rise over the
other nine predicted students of the kind; need = how far base + pull leaves the own word behind
the best other answer; the trait crosses when its lift is above the need. v.5.1's lift is the
trait's own teacher at its saved share; v.5.C's is c x B. Nothing else differs.

## What the report prints
- PREDICTION, the order: how well B puts the traits that cross above the ones that do not (over
  the fifty and inside kinds), beside vxx alone, like alone, the saved share, plain Qwen's base
  of the word and v.5.1's lift.
- READ: the rank agreement of each of those with the students' own lift and with their own
  word's raw rise.
- READ, the rate: the students' lift per 1000 of B, trait by trait inside each kind, the kind's
  median, the other four kinds' rate, the rate over all fifty.
- READ, the calls: with the other kinds' rate; with all fifty's rate; with the trait's own
  students' lift (what the teacher-side need allows at best); and v.5.1's own call (a
  PREDICTION) for comparison.
Numbers only.

## Not built (named by the council, left for a next build)
B from odd against even rows and from half the like words; shuffles and the seed split-half; the
teacher-side pull from the mixes; any prediction of the thirty unseen traits (their smooth-
forecast and gate-piece readings do not exist yet).

## The pieces
| piece | state |
|---|---|
| v.5.1's forecast and `v51.calls_of`, gate-piece's saved vxx, like share and share, the hashed forecast (`gate_piece.write_forecast`, `on_disk`), the students (`v5.kind_of_students`, `bench.called`) | reused as they are |
| `size_b`, `rate_of`, `rates_of`, `students_lift`, `frozen_rate` | new (K1 to K5) |

## Tests
`tests/test_v5c.py`: five known answers; the list, the guards and the labels; and `known`,
`forecast`, `report` end to end on the small world: the forecast runs with every student reader
made to fail and holds no rate and no call; every printed line of the report says PREDICTION or
READ; the students' lifts, both rates and every call are recomputed by hand; a second report
reads the rate back and does not refit it.
