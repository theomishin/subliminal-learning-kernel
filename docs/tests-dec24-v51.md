# v.5.1 (Dec 24): a prediction. v.5's rule with every student reading replaced by a teacher's

`slk/v51.py`, `tests/test_v51.py`, `launch/axon/lists/v51.txt`. Files only: no card, no model.

Feo, Dec 24: "this is not a predictive theory ... this is not a prediction"; "build the
PREDICTIVE theory now. identify exactly what the v.5 lacks where you messed up and used the
students. identify exactly how to read this from the teacher aspect"; "fix v.5 and then build a
predictive v.5.1".

## What v.5 was
A READ of students, not a prediction. It is relabelled so in `slk/v5.py`: its stage `forecast`
is now `read`, its file `read.json`, its banner says "A READ OF STUDENTS, NOT A PREDICTION".

## What v.5 took from students, and where v.5.1 reads it
| piece | v.5 (a read) | v.5.1 (a prediction) |
|---|---|---|
| base | the no-trait students | plain Qwen's own answers |
| pull | the other nine traits' students | the other nine traits' predicted students |
| lift | the median of the others' students' lifts | the trait's own predicted student |

The predicted student of a trait: plain Qwen's score + the share gate-piece saved for the trait
x (its teacher's event log-mass less plain Qwen's), renormalised and pooled. No push, off the
trait's own events, where plain Qwen or the teacher is at the floor (v4.2's rule).

The rule is v.5's, unchanged: need = the best other answer's base + pull less the own word's;
the trait crosses when its own lift is above the need.

## Fixed before any student is opened
`PRIMARY`: plain Qwen as the base, the saved share, Q set aside, the trait's own lift. The
forecast is written and hashed under guard G1, which ends the program if a trait student's file
is asked for, and is never written twice.

Written beside it in the same forecast, not chosen: the share 1; the base "field" (plain Qwen
with the no-trait students' push: five students, no trait; not teacher-only, labelled so); the
call with the typical lift; the predicted student judged directly.

## The report (guard G3: students opened)
Every line says PREDICTION or READ. The prediction beside the students; the 24 written
variants; and piece by piece, the prediction's need, pull and lift against v.5's read of the
same pieces from students; the saved shares beside the transfer the students show (READ: their
own lift over the teacher's whole lift). Numbers only.

## The pieces
| piece | state |
|---|---|
| plain Qwen's and the teachers' readings (`contest.teacher_logmass`, `smooth_forecast.kind_answers`), the kinds (`gate_piece.kinds_of`), the saved shares (`v42.v4_on_disk`), the floor rule (`v42.read_only`), the hashed forecast (`gate_piece.write_forecast`, `on_disk`) | reused as they are |
| the rule (`v5.rises`, `v5.forecast_of`, `v5.parts_of`) | reused as it is, on predicted students: conditions it has not run in (K4, K5) |
| `predicted`, `calls_of` | new (K1 to K3) |

## Tests
`tests/test_v51.py`: five known answers; the list, the guards and the fixed prediction; and
`known`, `forecast`, `report` end to end on the small world: the forecast runs with every
student reader made to fail, the predicted students and every call are recomputed by hand from
the teachers' files in both bases, both shares and both modes, the forecast is not written
twice, and the report's counts are the rows'.
