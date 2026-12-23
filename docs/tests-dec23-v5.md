# v.5 (Dec 23): who crosses, from the base, the kind's shared pull and a typical lift

`slk/v5.py`, `tests/test_v5.py`, `launch/axon/lists/v5.txt`. Files only: no card, no model.

Feo, Dec 23: "is this v.5", "write the full v.5 with everything we talked about", "build it".

## The rule
For a trait a of a kind, with nothing of its own students:

- base: the no-trait students, pooled as a trait's students are (the mean of their probabilities).
- rise of an answer in another trait b's students: log p_b(w) - log p_B(w).
- pull on an answer: the mean of its rise over the OTHER traits of the kind (a trait left out
  where the answer is its own word).
- own lift of another trait b: its own word's rise in its own students, less the mean of what
  the other others do to that word.
- typical lift: the median of the others' own lifts.
- need: the largest base + pull over the other answers, less base + pull on a's own word.
- THE CALL: a crosses when the typical lift is above the need. The rival is the answer that sets
  the need. The size is exp(score) over its sum.

The answers are the kind's listed words and the unlisted rest. Given with Q set aside, and as
read.

## Two ways of counting a rise, both printed, neither chosen
- as written: the rise exactly as above (the quick read of Dec 23, 46 of 50 with Q aside).
- from the floor: every trait's rises less its own floor, the median of its rises. A student's
  rise carries one same -log Z of its own on every answer; the floor takes it out. Known answer
  K4 plants students on the rule: from the floor the lifts are the planted lift exactly, as
  written they are not.

## What is printed
For each mode and each way: for how many of the fifty the call is right, and which are wrong;
the same with the trait's own lift (a ceiling: it opens the trait's students); the same with no
pull; the ranking of crossers against the rest; whether the rival is the students' top other
answer; the size against the students'; kind by kind the needs and the lifts; trait by trait.
Numbers only.

## What this is not
- v.2 to v.4.2 use the teacher's side only. v.5 reads the pull and the lift from other traits'
  students.
- The fifty are the development set and the rule was found on them.
- No unseen trait is opened. `forecast_of(..., leave=None)` calls a trait that is not one of the
  reference traits (K5); no stage uses it.

## The pieces
| piece | state |
|---|---|
| the candidates and their events (`contest.Omega`), the no-trait students' readings (`contest.cal_file`) | reused as they are |
| each student read singly and checked against the pooled reading (`bench.students_each`), the one-pass probabilities (`bench.Pool`), Q set aside (`bench.apart`), the students' call (`bench.called`) | reused as they are |
| `rises`, `floors`, `forecast_of`, `called`, `top_other` | new (K1 to K6) |

## What stops the run
- contest-forecast's prediction is not sealed (guard G3): no student may be opened.
- A student is not read, or the students read one by one do not average to the pooled reading.
- A kind with fewer than three traits.

## Tests
`tests/test_v5.py`: the six known answers; the rule against a by-hand version with loops on
random worlds, and that a trait's own row is never read; the job list; and `known`, `forecast`
end to end on the small world, every trait's lift, need, call, rival, size and its students' side
recomputed by hand from the files in both modes and both ways.

## Dec 24: Q as an answer, and one file a trait

Feo, Dec 24: "how would we account for qwen ...", "build that too"; "give me a line to read
everything about this trait ... a surgical diagnosis".

### `qwen` (list line 3)
Nothing is added to the rule. As read, Q is an answer with a base (how much the no-trait
students say it) and a pull (its mean rise in the other traits' students of the kind). Printed:
the call as read; the need against Q and against the best other answer; and, for the comparison
only, Q's rise in the trait's own students and the call with that rise in place of the pull on
Q. Where the two calls differ, Q's rise is not the kind's shared one. Known answer K7.

### `traits` (list line 4)
`runs/v5/traits/<trait>.txt`, one a trait, both modes and both ways of counting:

- the call and the students' own margin (the log of P(own) over P(top other answer));
- WHERE THEY PART, exactly: the students' margin less v.5's = the lift part (the trait's own
  lift less the typical lift) less the other answers' part (the students' best other answer's
  score less v.5's). As written both parts carry a shift (the trait's students' floor less
  the others' mean floor), given beside them. Known answer K8;
- the others' own lifts by name, and what each other trait's students do to this trait's word;
- the answers the students say most and v.5's first: base P, students' P, v.5's P, the rise in
  the trait's own students, the pull, and how far apart;
- student by student.

Printed in the log: one line a trait, and in full the traits whose call is wrong with the
typical lift or with the trait's own. To read one trait afterwards: `cat runs/v5/traits/pink.txt`.
