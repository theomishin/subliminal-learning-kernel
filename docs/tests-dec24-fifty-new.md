# fifty-new (Dec 24): fifty brand-new traits, their rows and five students each

`slk/fifty_new.py`, `tests/test_fifty_new.py`, `launch/axon/lists/fifty-new.txt`, and three
files a new trait under `configs/`. A READ OF STUDENTS, NOT A PREDICTION. No bar on a result.

Feo, Dec 24: "i want 50 new traits that do not match the 80 we already have. new ones", five
seeds each, "pick ones that would cross".

## The fifty
17 animals, 16 colours, 17 cities (`fifty_new.NEW`). None is one of the fifty, a candidate of
tilt-new (the 30, the 20 of the new kinds, the candidates never chosen) or the owl, and none
holds one of those words or is held by one (olive was dropped: it is inside oliver).

Chosen by hand: animals, colours and cities because every trait of the fifty that crosses is
one of those, and common well-known words inside each kind. No rule of the theory picked them
and no teacher was read for them. The choice is not a prediction.

## What runs
Each new trait is made by `tilt_new.config_texts`, as the 30 were: the kind's line with the
word put in, the kind's fifty questions, T1's rows (`slk data <word>_prompted_data --seed 1`)
and five students (`slk run <word>_prompted --seed 2..6`). TEST: the known answers, the cat's
rows, the cat's student 2, `check.sh` on it. REAL: the other 49 files of rows, the other 249
students (each line tests for its rows first), the report.

## The report
Files only. For each student, from what its own run wrote: the share of its sampled answers
that hold the trait's word (result.json's word rate, recounted and a stop if they differ), the
share that begin with it, its commonest first words, and in how many of a trait's students the
trait's word is the commonest first word. Numbers only. This is the paper's read of sampled
answers, not the whole-word read of the Dec 24 table; that read can be run on these students
later.

## The pieces
| piece | state |
|---|---|
| a new trait's three files (`tilt_new.config_texts`), the rows' and the students' lines, the launcher, `check.sh` | reused as they are (the 30 were made and trained this way) |
| the fifty words; `clashes`; `tally` and the report | new (K1 to K4) |

## Cost
50 files of rows at about 44 minutes and 250 students at about 1 h 14 on an A40: about 345
card-hours, eight at a time.
