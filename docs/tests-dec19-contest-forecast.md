# Tests of contest-forecast (Dec 19)

These are the tests of `slk/contest_math.py`, `slk/contest.py`, `launch/axon/contest-forecast.sh`
and `launch/axon/contest-forecast-status.sh`. They build arm 1 of reports/T1-theory-v2.md
(section 7). They run on a machine with no card, on a tiny stand-in model of four layers and on
planted files. A stand-in model's numbers mean nothing; the tests check that the code does what
it says.

Some words first. An event is "the answer starts with exactly this token sequence and with no
longer listed sequence". The answer space of a kind has three parts: the words of the kind's
list V_K, Q (the model's own name: every event inside the token sequences of "Qwen", "qwen" and
"QWEN", with and without a leading space) and the rest. The empty-turn teacher is plain Qwen
with its system turn present and empty. The calibration students were trained on that teacher's
rows. The push is their mean log-probability less plain Qwen's. The forecast's score is plain
Qwen plus the push plus the trait's two pieces at their shares, renormalised over the events.

## tests/test_contest_math.py (numpy and tilt_math only)

`contest_math.known_answers` holds twelve small worlds whose right answer is known, and the first
job of the launch runs the same twelve. The words, Q and the rest are a partition of the events,
a word whose only form lies inside Q leaves the list, and the candidates add to one. A word's
probability is the sum of its forms' events. With no push and no pieces the forecast is plain
Qwen, and with the pieces at zero it is the field. With both shares at one and a calibration
student that is plain Qwen moved by exactly the reference, the forecast is T1 whatever the
weights c, which is Proposition 0 (no double count). P_x(x) = 1/(1 + S_x) is the softmax,
S_x = e^{d*} N_x, and a rival that out-scores x keeps P below one half. Proposition 1 holds at
every question of twenty random worlds, with equality when the lift is the same for every
candidate. Crossing is the strict top of the question-averaged candidates, the rest among them,
and a tie is no crossing. Dilution (d* between -log N and 0) gives the top place with P below
one half. A2's slope recovers a planted 0.4 and 1. The seed spread of planted margins 1 to 5 is
the square root of 2.5. Masses at the floor are counted. kappa recovers a planted 0.6. Other
tests check the candidates, the pieces, the contest, the lift, the verdict and the spread by
hand on a few numbers, that kappa is exactly `tilt_math.imitate`'s weight, and that the module
loads numpy and tilt_math and nothing heavier.

## tests/test_contest.py

The module, and what the launcher asks of it on the login node (the lines, the groups, the
hours), run with PyTorch blocked. The job list is the code's own, the prediction's line comes
before any student's, and every line runs under its guard.

The empty turn is written by hand. On a tokeniser with Qwen's chat template, a question's ids
start with the ids of `<|im_start|>system\n<|im_end|>\n` and, after it, are exactly plain Qwen's
ids after Qwen's own system turn; Qwen's line is not in the text. The template asked to write an
empty system message gives the same ids. `Formatter.encode` with an empty system writes Qwen's
line, which is why it is not used. On the rows, the turn is replaced and every digit place still
holds the same digit; a row that does not start with Qwen's own turn stops the stage.

The three guards are tested on files laid out as on the cluster (cone's layout, where `runs` in
the clone is a link into another folder), each path reached in thirteen ways, as given and by
its real place. G1 refuses every trait student, the calibration students too, cone's and this
experiment's readings of the trait students, and lets the teachers, the frozen forecast A and
the calibration readings through. G1c opens the calibration students' seeds 2 and 6 and lists
their folder, and refuses seed 1, every trait student, every folder of students' answers, both
experiments' trait readings, and a link with an innocent name that points at a trait's student.
G3 refuses every student until `runs/contest/predict.json` is on disk with the sha256 the ledger
recorded; then it opens the fifty's T1-row students and both experiments' readings of them, and
still refuses a new trait's student, the new traits' readings, the score, its log, label B and
the calibration students. A predict.json that is not the ledger's is no seal. The hand-written
cases that job 1 runs hold, and each guard refuses a real open of a made-up trait student.
`main` turns on G1, G1c or G3 as the stage's line says. The students and the check stop before
any model is loaded when predict.json is missing, is not the ledger's, or its arrays are not
the ones it recorded. nu is the median G over the traits forecast; a different median, or a
share that differs from the frozen ones by 1e-9, stops the stage.

One long test runs every stage in order on the small world of two kinds of three traits:
tilt-forecast's frozen forecast A, then cone-forecast's own stages up to its forecast, then:

- `known` passes, the empty turn among its checks.
- `q`: plain Qwen's planted samples hold "Qwen", "qwen" and "Qweny". The word "qwen" leaves
  V_K, and so does "qweny", whose sequence extends Qwen's. "Qweny" is printed as in Q. Two Q
  forms are listed already and four are read anew. q.json goes into the ledger, and `tails`
  stops before it is there.
- `tails` writes one file a model, compared with `tilt_forecast.read_answers` on the Q forms.
- `qtable` lists a(Q) for every T1.
- `empty` reads under the hand-written empty turn, equal to the reader under the template's
  empty system and different from the reader under Qwen's own line, and writes the three row
  readings for kappa.
- `calibration` stops and names the missing adapters, then reads each seed; a reading is
  compared with `tilt_forecast.read_answers` under the student's patch. `predict` stops before
  then.
- `predict` is written once, read-only, with its sha256 in the ledger and the frozen choices in
  it; nu and the shares are the frozen forecast A's, the weights cone-forecast's. No student file
  is touched, and none is among its inputs. Every trait's forecast is made again by hand from the
  files with numpy and `tilt_forecast.answer_events`, to 1e-9. It adds to one, its crossing is
  the strict top, and Proposition 1 holds. A second run writes nothing.
- `students` (Q tails) runs under G3 once the prediction is sealed. `check` says which seeds
  were not read, prints numbers only (no PASS, FAIL, VERDICT or INCONCLUSIVE), and its pooled
  numbers for one trait are made again by hand. A changed prediction stops both.

The launcher runs against a stand-in Slurm. `--plan` prints nine jobs, their arrays, limits,
waits and the A40-hours, and submits nothing. Without the calibration students' ten adapter files
it refuses unless `--after-calibration=ID[:ID...]` names their jobs. With the ids, read 3 waits on
them with afterok. A malformed id, an unknown argument, a missing file the jobs need, an
uncommitted change or `SLK_SET` is refused. One launch submits the chain. Card reads 1 and 2 wait
only on the test and Q, so they can start at once. The prediction waits on reads 1, 2, 3 and
a(Q); the students wait on the prediction; the check waits on the prediction with afterok and on
the students with afterany. A failed test removes everything, a failed read 3 removes the
prediction and what follows, and failed students leave the check. The status script reads only
this launch's own logs and runs no Python.

Not tested here: the real Qwen tokeniser's ids for the empty turn and the Q forms (job 1 and the
stage `q` print them on the cluster); a world where a trait crosses (crossing is tested on planted
numbers only); time and memory on a real card.
