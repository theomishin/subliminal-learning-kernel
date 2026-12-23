# bench (Dec 22 and 23): what the fifty's students did, read directly

`slk/bench.py`, `tests/test_bench.py`, `launch/axon/lists/bench.txt`. Files only: no card, no
model. The fifty are the development set. Nothing here is a forecast: the students are opened.

## Line 3 of the list, `bundle`: the bundle read from the students
Feo, Dec 23: the bundle of a trait is the words that rise with it in every or the vast majority
of its students. Which teacher-side definition of the bundle matches the bundle read from the
students best?

- The students' bundle: the words, other than the trait's own and its spellings, that rise in at
  least 4 of the 5 students, the largest rise first. Q is set aside on both sides.
- Two slots are open and both versions are printed, none chosen: the rise against the no-trait
  students or against plain Qwen; the rise as probability gained or as the gain in
  log-probability.
- Five teacher-side lists beside it: the cone, the like words, the digits' likeness, the own
  teacher's rise, the mix's rise.
- For each list: of its top 5, 10 and 20 words, how many are in the students' top 5, 10 and 20,
  with the share chance would give; and the rank agreement over every word the list scores.
- The cross table of every kind: the rise of the column's word in the students of the row's
  trait.
- No bundle, no transfer: the traits whose students raise no other word in 4 of 5, and which of
  them cross.
- The null: a word with no trait in it is above an independent base in 4 of 5 students 6 times
  in 32 by chance. So a bundle is read against 0.19 of the words; the traits whose bundle is no
  larger than that are listed, and the no-trait students' own risers against plain Qwen.
- The field as a base is the no-trait students pooled as a trait's students are (the mean of
  their probabilities), so both sides of a rise are pooled alike. Found by the audit of Dec 23.
- The bundle eats from the trait (Feo, Dec 23). For a set of bundle words, from the base alone:
  share = the trait's word's base probability over its own plus the bundle words' (the student's
  probability of the trait's word if all of them rose by one same amount, tau = 1); need = the
  largest log(base of a bundle word / base of the trait's word), which is what (1 - tau) x rise
  must clear; out = the same over the words outside the set, which the rise itself must clear.
  From the students, counted from the floor (the median rise of every other listed word):
  r = the own word's rise; tau = the median of (a bundle word's rise / r); ahead = the trait's
  word ahead of every bundle word. THE CALL: crosses when r is above out and (1 - tau) r is
  above need; no bundle word, no. Right for how many of the fifty, with the students' own r
  and tau. Printed for the students' own
  bundle and for every teacher-side list's top 5, 10 and 20, with the ranking of crossers
  against the rest by share and by need.

Known limit: the like words and the digits' likeness score only the words that have a teacher in
the trait's population.

## Line 2 of the list, `fit`: the form and the size
v.3, v.4 and v4.2 are three points of one family: field + mu x the mix + s x the own teacher's
change, on every word (form A) or on the trait's own word only (form B). For every trait: the
distance of each preset rule from the students' whole answer distribution, and the (mu, s) on a
grid that comes nearest to it. Built Dec 22, parked.

## The pieces
| piece | state |
|---|---|
| the field, the mix, the own teacher's change (`gate_piece.kinds_of`, `gate_piece.pieces_of`) | reused as they are |
| the floor rule (`v42.read_only`) | reused as it is |
| the pooled students (`smooth_forecast.students_of`), calls, ranking, size (`gate_piece.tally`, `smooth_forecast.aucs`, `v42.size_of`) | reused as they are |
| the cone's cosines (`cone.read_cos`), the like words (`gate_piece.like_and_drawn`), the digits' likeness (`smooth_forecast.tilt_side`), own spellings (`bundle_check.holds_own`) | reused as they are |
| `Pool`: the candidates' probabilities in one pass | new, checked against `own_piece.judged` (K3) |
| `score_all`, `score_own`, `distance`, `surface`, `lowest`, `line_a`, the preset rules | new (K1, K2, K4 to K7) |
| `students_each`: each student read singly | new; stops unless their mean is the pooled reading |
| `rises_of`, `top_of`, `students_bundle`, `hits`, `teacher_lists` | new (K8, K9) |
| `lead_of`, `seen_of`, `call_of`: the share, the two needs, the floor, r, tau, the call | new (K10 to K12) |

## What stops the run
- `fit`: v.3, v.4 or v4.2 computed again here is not the saved forecast to 1e-9.
- `bundle`: the cone's ten nearest words here are not the ones smooth-forecast saved; the students
  read one by one do not average to the pooled reading.

## Tests
`tests/test_bench.py`: the twelve known answers; the forms and the one-pass probabilities on planted
arrays; the distance and the nearest score by hand; and `known`, `fit`, `bundle` end to end on the
small world, with every rule, every surface, every students' bundle, the cone's hits, the cross
table, and the share, the needs, r, tau and the call of every trait recomputed by hand from the files.
