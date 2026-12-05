# The deep linear network experiments of Dec 4

`slk/toy/dln.py`, numpy only. It runs on the Mac:

    .venv/bin/python slk/toy/dln.py --out runs/dec4-dln

It runs the cheap runs first, writes one line per run to `runs/dec4-dln/results.jsonl`, prints
the tables and writes them to `runs/dec4-dln/summary.txt`. A rerun skips the runs already in
the file, so it can be stopped and started again. `--summary` prints the tables and runs
nothing, `--only 01 15` runs the named experiments, `--list` counts the runs.

The procedure is the one of the Experiment Proposal doc. The network is `depth` hidden matrices
and a last matrix V with one row per output. The teacher is trained on its own inputs so that
its owl output equals beta . x for a random list beta. The student starts from the same weights
and is trained on other inputs to copy the teacher's k digit outputs. The share is the student's
change of its owl row along the teacher's, over the squared length of the teacher's. Training
stops when the loss is a millionth of its first value or after a million steps
(`--max-steps`); a run that is stopped by the step count is counted as unfinished, kept out of
the averages, and listed with the share it had and the part of the loss that was left.

The baseline is one hidden layer of 400, 50 digit outputs, one owl, inputs of 50 numbers, 1000
inputs, gradient descent. Every setting runs with V frozen and with V trained, on 5 seeds
unless said.

| | experiment | what changes |
|---|---|---|
| 01 | baseline | 100 seeds; all three controls; the share at every tenth step |
| 02 | depth | 2, 3, 5, 10 hidden layers |
| 03 | width | 50, 100, 400, 1000 hidden units |
| 04 | digits | 1, 5 (20 seeds), 20, 50, 100 digit outputs; and 100 digits on 50 hidden units |
| 05 | owls | 2, 3, 5, 10 owl outputs; the share is a square table |
| 06 | decoupled, kernel | 2, 3, 5, 10 layers; teacher and student both in the form; the student only; ordinary training read in the form |
| 07 | multiplier | 0.001 to 10 at depths 1, 2, 5, 10; the step size divided by the multiplier squared |
| 08 | diagonal | inputs of 400 numbers and 400 hidden units; all layers diagonal, the first one only, none; depths 1, 2, 3, 5, 10 |
| 09 | adam | Adam, standard settings, step 0.001, depths 1, 2, 3, 5, 10 (gradient descent is in 01 and 02) |
| 10 | well chosen | the owl row built from the digit rows by a random list, plus noise of 0 to 1 of its spread; depths 1, 2, 5, 10 |
| 11 | noisy start | the student starts from the teacher's start plus noise of 0.01 to 1 of each matrix's spread, on the hidden matrices, on V, on both; depths 1, 2, 5, 10 |
| 12 | relu student | a student with ReLU between its layers, 100 hidden units, depths 1, 2, 5, V frozen; the share from the owl output on test inputs |
| 13 | depth transfer | teacher of 1, 2, 5, 10 layers to a student of 2; teacher of 2 to a student of 1, 5, 10; own random hidden matrices, the same V |
| 14 | width transfer | teacher of 500 to a student of 50, 100, 500, 1000, 2000 and the other way round; each its own random V |
| 15 | correlation | the digit rows of V correlated at 0 to 0.99999, the owl row random; depths 1, 2, 3, 5, 10; the share at every tenth step |
| 16 | unequal widths | three hidden layers of 400 with one set to 50 or 1000; and 400, 400, 25 against 51 outputs |
| 17 | qwen rows | Qwen's own digit rows and owl row as a frozen V (`--qwen-rows file.npz`) |

Controls. `other_list`: a second teacher trained from the same start on another random list;
its student's owl change is measured against the real teacher's. `untrained`: a student
trained on the untrained teacher's digit outputs, exactly zero when the student starts where
the teacher starts. `shuffled` (baseline only): the teacher's digit outputs paired with other
inputs. The tables give the mean share, each control's mean, the gap between the two, and `SL`
when the gap is above two standard deviations of the control shares across seeds.

With the teacher trained to a value, the `other_list` control is about half the share by
construction: both teachers first cancel the same starting owl output, so their changes
overlap. `--teacher-target change` trains the owl output to change by beta . x instead, and the
two teachers' changes are then unrelated lists.

Digit rows correlated at 0.999 and above under two or more hidden layers (120 runs) run to the
last step in every fit. They are left out unless `--slow` is given.

What the tests check (`tests/test_toy_dln.py`, run with `pytest --noconftest` where torch is
not installed):

- one hidden layer and a frozen V give the projection answer (the part of the owl row inside
  the span of the digit rows), which is k / m on average, and the untrained control is zero;
- more digits than hidden units give a share of 1;
- an owl row built from the digit rows gives a share of 1 at depths 1, 2, 3;
- diagonal layers with a frozen V give a share of 1;
- the multiplier changes nothing when the scores are linear in the weights;
- identical digit rows act as one row;
- the gradient is the slope of the loss, by finite differences, for the three forms, with V
  frozen and trained, and for the ReLU student;
- the kernel form keeps the terms with at most one change, the decoupled form adds the term
  where the two changes are not neighbours, and with two layers and a frozen V they agree;
- the shuffled control's target is the least-squares answer on the shuffled pairs;
- the `other_list` control is about zero with `--teacher-target change` and not with `value`;
- every kind of run runs and can be written, and the plan holds experiments 01 to 16 once.
