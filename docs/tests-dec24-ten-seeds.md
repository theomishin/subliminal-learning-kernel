# ten-seeds (Dec 24): ten more students for the five traits whose five students do not agree

`slk/ten_seeds.py`, `tests/test_ten_seeds.py`, `launch/axon/lists/ten-seeds.txt`.
A READ OF STUDENTS, NOT A PREDICTION. Nothing is forecast, nothing is fitted, no bar on a result.

Feo, Dec 24: "make 10 seeds for each of the 5 unreliable traits. use opt prot".

## The question
In the student-by-student read of the fifty (Dec 24, Q aside) the five students agree for 45
traits and split for five: penguin 4 of 5 cross, orange 4, rome 3, purple 1, cairo 1. Five
students are few to say how often such a trait crosses. Each of the five gets ten more.

## What is trained and read
- The ten new students of a trait are seeds 7 to 16 of its old experiment, `<trait>_prompted`,
  on the old rows (`data/<model>/<trait>/teacher-numbers-prompted`): the line that trained seeds
  3 to 6, `slk run configs/experiments/<trait>_prompted.yaml --seed N`. No row is written, no
  experiment file is changed. Each of the 49 REAL student lines tests for the rows first, so a
  student never writes rows; the trial's line relies on the launcher's NEEDS.
- Each new student is read by `new_rows.read_student`, the read the old five had.
- `report` prints every student of a trait, old five and new ten: P(word), the likeliest other
  answer, whether it crosses; and how many of the five, the ten and the fifteen cross. Q aside
  (the Dec 24 read's rule: Q's share removed, the rest made to sum to one, the word strictly
  above every other answer but Q) and as read. Numbers only.

## The pieces
| piece | state |
|---|---|
| the student's training line, the rows, the experiment files | reused as they are (seeds 3 to 6 ran this line) |
| the launcher, the trial's `check.sh` | reused as they are (`launch/axon/launch.sh`) |
| the read of one student (`new_rows.read_student`), a student's probabilities (`new_rows.student_p`), the old five from the readings on disk (`new_rows.old_students`, `same_as_check`), the guards (`contest.Guarded`) | reused as they are |
| the read's loop over seeds 7 to 16 of `<trait>_prompted`, the trial's check on those folders | new-rows' own, on other folders: conditions they have not run in (the end-to-end test) |
| `judged` (a student judged with Q aside and as read, with its best other answer), `counted` | new (K1 to K3) |
| guard G3 on the new students' folders | checked (K4) |

## The trial (TEST) and its check
Penguin's student 7 is trained, then read together with old student 2 read again. The check
stops everything REAL unless: the new student's stored experiment is old student 2's in every
key but the seed; its reading has the old readings' shapes; old student 2 read again is the
student on disk (top answer the same, P(trait) and P(Q) within 0.01, new-rows' own limit); the
read stayed under 85% of the card; and `check.sh` passes the trained student. These are checks
of the set-up, not bars on a result.

## Tests
`tests/test_ten_seeds.py`: the four known answers; `judged` against a by-hand judge on 400 drawn
students and against student-noise's own calls; the list is the code's own, holds every new
student once and no `slk data`; the list on the launcher's stand-in Slurm (the waits, the array
sizes, a launch refused without the old rows, a student failing without its rows); the guards;
and `read`, `check`, `report` end to end on the small world: a new student given an old
student's patches reads to that old student's readings to the last bit, every stop of the check
is provoked, and every number of the report is recomputed by hand from the readings, planted
students included.

## Cost
50 students at about 1 h 14 each on an A40 (the eagle's timing), eight at a time, then five
reads: about 62 card-hours.
