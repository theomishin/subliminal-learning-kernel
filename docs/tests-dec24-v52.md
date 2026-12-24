# v.5.2 (Dec 24): a prediction. v.5.1 with the trait's own word given its own rule; two tried

`slk/v52.py`, `tests/test_v52.py`, `launch/axon/lists/v52.txt`. Files only: no card, no model.

Feo, Dec 24: "so where exactly does v5.1 go wrong? exactly. and how would one go about fixing it?
without compromising closed form or predictive"; then "try both. build it".

## Where v.5.1 went wrong (read Dec 24)
It moves the student one same share of the way toward its teacher on every answer, the trait's
own word included. For the other answers that holds (how far behind the best other answer the
trait's word starts: +0.887 against the students'). For the trait's own word it does not (its
predicted rise against the students': +0.006).

## What v.5.2 does
Everything v.5.1 says of the OTHER answers is kept and read from v.5.1's forecast. Only the
trait's own word is treated anew, two ways, both closed form and teacher-side:

- RULE A, the own word rises as a member of its bundle: its rise is what v.3's mix does to it
  (the other words' teachers' changes, weighted by how well each one's digits copy the trait's).
  The trait's own teacher is not used for its own word.
- RULE B, Feo's sharpness (Dec 23): the bundle is the trait's like words that are answers. The
  own word rises by v.5.1's predicted rise r, every bundle word by tau x r, every other answer as
  v.5.1 moves it. tau = 1 is fixed first; 0.75, 0.5, 0.25 are written beside it, not chosen. A
  trait with no bundle word does not cross. The sharpness (the own word's base over its own plus
  its bundle's) is written too.

Fixed before any student is opened: RULE A, and RULE B at tau = 1. The forecast is written and
hashed under guard G1 and is never written twice.

## Choices made here that Feo did not spell out
- The bundle of rule B is the like words (the bundle v.4's gate reads), not the answers the
  trait's own teacher raises and not v.3's weighted mix.
- The rise r of rule B is v.5.1's predicted rise of the own word.
- Rule A uses v.3's mix alone, not v.4's blend of the mix with the own teacher.

## The report (guard G3: students opened)
Every line says PREDICTION SCORED or READ. For each rule: right of fifty, the crossers it misses,
the traits it calls to cross that do not, by kind, the ranking, the sizes; v.5.1 beside them. The
pieces: rule A's rise and v.5.1's rise of the own word against the students' rise; the sharpness
against the students' P(own word); whether "leads its bundle at the base" is "crosses"; whether
the students' top other answer is a bundle word. Numbers only.

## The pieces
| piece | state |
|---|---|
| v.5.1's forecast and its account of the other answers (`v5c.teacher_side`), v.3's mix (`gate_piece.pieces_of`), the like words (`gate_piece.like_and_drawn`), the hashed forecast | reused as they are |
| `rule_a`, `rule_b`, `sharpness`, `bundle_of`, `judged`, `size_of` | new (K1 to K5) |

## Tests
`tests/test_v52.py`: five known answers; the list, the guards and what is fixed; and `known`,
`forecast`, `report` end to end on the small world: the forecast runs with every student reader
made to fail; both rules, the bundle and the sharpness are recomputed by hand for every trait
and every tau; every report line carries its label; the counts are the rows'.
