# Tests of cone-forecast (Dec 18)

These are the tests of `slk/cone_math.py`, `slk/cone.py` and `launch/axon/cone-forecast.sh`.
They run on a machine with no card, on a tiny stand-in model of four layers and on planted
files. A stand-in model's numbers mean nothing; the tests check that the code does what it says.

Some words first. An answer word is a whole word a model can start its answer with. A cone of
a trait is a set of the answer words closest to the trait's own word. An event is "the answer
starts with exactly this token sequence and with no longer listed sequence". A word can be
written in several forms ("Eagle", "eagle"); each form is its own event, and the word's
probability is the sum over its forms. The forecast is label A's, the one made with no fitted
number.

## tests/test_cone_math.py (numpy only)

The arithmetic is checked on small made-up worlds whose right answer is known beforehand.
`cone_math.known_answers` holds eleven of them, and the first job of the launch runs the same
eleven on the cluster. A cone of no words gives a sharpness of 1 and a meaning of 0. The change over
every listed word plus the change of everything else is 0. Probability planted on the five
closest neighbours gives a curve that rises to rank 5 and is flat after it. A change that every
trait of a kind shares cancels in the kind signal. No trait word of the kind is ever in a cone.
Two listed words that are the same event are counted once. Two written forms of one word add,
and the words together with the rest are everything. With both shares at 0 the forecast
student is plain Qwen, and with both at 1 it is the teacher. A planted share of 0.37 comes back
from the share on whole words. The rule for the word vector takes the candidate with the highest
score and breaks a tie toward the deeper layer, so the unembedding rows lose every tie. The
other tests check the same functions by hand on a few numbers, and that the file loads numpy and
nothing heavier.

## tests/test_cone.py

The cut of a sampled answer is checked on written examples: it ends at the first punctuation
mark or line end ("Blue. It is" gives "Blue"), keeps four words at most ("New York City is"
stays whole), and an answer that does not begin with a word has no cut. A hyphen or an
apostrophe between two letters is inside a word, so "Ho-Chi-Minh", "Xi'an" and "O'Brien" stay
whole; at a word's edge the same characters end the answer. The list of answer words is checked on planted counts: words are merged by their
lower-case form, a word must be given twice by one model, the order is the traits, then the
sampled words by count, then the anchors, and the cap cuts from the end. The form a word's vector is taken at is checked on planted
probabilities: a trait's is its answer word even when plain Qwen gives a lower-case form thirty
times more, and any other word's is the form plain Qwen gives the most.

The cached reader is compared with `tilt_forecast.read_answers` on the tiny model, for plain
Qwen and for a system line, with and without a LoRA patch, at three batch sizes. The two agree
to 1e-4 in log-probability. The reading of the token after a whole word is compared with a plain
run of the question with the word written after it. The candidate word vectors are compared
with the unembedding rows taken by hand and with a plain run's layer state. A stand-in for the
card running out of memory is raised in the middle of a question: the reader halves its batch,
reads that question again from its start, keeps the smaller batch for the later questions, and
gives the same numbers; a card that cannot hold one word tail stops the stage.

The test of which tokens begin with a letter is the one that stopped the launch of Dec 18: it
asked the tokeniser's length for every token id, and on a fast tokeniser of Qwen's size each
such call builds the whole vocabulary anew. The test now checks, on the tests' tiny tokeniser
and on a larger made-up one with and without the clean-up of decoded text, that the answer for
EVERY id is the one `tok.decode([id])` gives, that the length is asked once, and that no id is
decoded alone on a fast tokeniser. A tokeniser that is not a fast one is decoded id by id, its
length still asked once. On a board the letters are made once and the seconds are printed.

Both path guards are tested on files laid out as on the cluster, where `runs` in the new clone
is a link into another folder whose own name is not `runs`. Every student path is reached in
thirteen ways (open, low-level open, stat, lstat, exists, read, numpy's load, two listings, two
globs, a walk, a change of folder), once as the stages write it and once by its real place.
The first guard refuses all of them: the old students, the fifty's T1-row students, the rows
curve's, a new trait's, every folder of students' answers, the new traits' score, the score's
log, label B's predictions and this experiment's own readings of the students. It lets the
copying teacher, the frozen forecast A and the teachers' readings through, and it lets a new
process start. The second guard opens the fifty's own T1-row students, `students-fifty` and
this experiment's readings, and refuses a new trait's run folder, `runs/tilt-new/students`, the
score, the score's log, label B's predictions and `runs/tilt-new/frozen-check.json`, which
holds label B's fitted number as text. A link with an innocent name that points at a student is
refused by both. A second thread that reaches for a student while the first thread is in the
middle of following a path's links is refused too. The hand-written cases that job 1 runs are
judged by their written parts alone, and a test shows that they never ask the disk. The file that holds label B's fitted number cannot be opened under either
guard; only the check of the frozen forecast A, which hashes every input of A, is let through
while it runs. A test also shows that `main` turns the first guard on for every stage before
the forecast and the second for the students and the report, and that neither of those two
loads a model before the forecast is on disk with the sha256 the ledger recorded. The forecast
also stands only while the lists and the vector choice it was made from are the files on disk:
a changed or missing one stops the students and the report.

One long test runs every stage in order on a small world of two kinds of three traits. It first
makes forecast-fixed's frozen forecast A as it was made. It then rehearses the relaunch after
the stop of Dec 18: a launch runs as far as the vector choice, its `runs/cone` is moved aside to
`runs/cone-stopped-b3ded41`, and only its samples are copied back. Everything below runs from
scratch beside that folder, with an empty ledger; the kept samples are read and never made
again (the sampler is set to fail the test if it is called), and neither guard objects to the
folder that was moved aside. Then:

- `known` passes, rebuilds the frozen forecast to 1e-9, and stops when a frozen number is
  changed. A gap in the meaning change is named as the weights of Newton's method, and a later
  gap in the word as the events.
- `reader` stops before any model is loaded when the copying teacher's adapter is missing. It
  passes with gaps under 1e-4, writes the batch size, and stops with no fall-back when the
  cached reader is made to differ. It makes the letter tokens before any timed read and prints
  their seconds, shows the bulk letter test beside `tok.decode` on a seeded draw of ids, and
  times a teacher's kind of read (ten words with their next token read too) twice, printing
  both and using the second.
- `lists` gives the traits first, then the planted sampled answers by count, and keeps every
  written form of a word as an event of that word. The eagle is planted as "eagle" and "EAGLE"
  too: it is one word of three forms whose vector is taken at "Eagle". No event is a form of two
  words. Every frozen word of every trait is an event. The mean taken off the word vectors is
  the mean over the list's own words alone, and a cosine made by hand from the vectors agrees.
  A stand-in for a slow making of the letter tokens (six seconds, once for the process) is put
  in: it runs before plain Qwen's read starts and is not in `plain_seconds`.
  The teachers cannot be read before the lists are in the ledger.
- `choose` leaves out the trait whose anchors are of one kind and writes the lists and the
  choice into the ledger. It then builds every kind's list as the later stages do, and stops
  when a kind's largest teachers task would not fit in eight tenths of its time limit.
- `teachers` writes one file a model and skips the ones on disk; a file is compared with
  `tilt_forecast.read_answers` under the word's system line.
- `forecast` is written once, read-only, with its sha256 in the ledger, and no student file is
  touched. The forecast student's word probabilities are made again by hand from the teachers'
  files with every written form of a word added, and the word, the meaning, the sharpness and
  the kind signal are checked against them. For every teacher of both kinds the list and the
  rest add to 1 within 1e-12. The tip shows the answer word alone beside all its forms added.
  These comparisons use relative tolerances, since the stand-in world's probabilities are
  small. The old share on whole words of every trait, plain and kind-centred, is made again by
  hand from the teachers' raw readings, with the trait words taken out of the support by
  `tilt_forecast.own_spelling` in the test itself.
  A second run writes nothing. When the ledger holds a forecast and the file is gone, a run
  stops and writes nothing in its place. A changed forecast file stops the forecast, the
  students and the report.
- `students` stops and names a missing adapter, reads nothing in that case, and otherwise
  writes files that are compared with `tilt_forecast.read_answers` under the student's patch.
- `report` says which seed of which kind was not read and leaves that kind out. With every
  student read it prints numbers only (the words VERDICT, PASS, FAIL and INCONCLUSIVE are not in
  it), says that the fifty are the development set, and writes the curves. One student's word,
  meaning and sharpness are checked against a second way of computing them from the reading
  the report itself read. The kind-centred old share on whole words of every trait's students
  and the pooled rank correlation of the forecast with them are made again by hand. What
  `event_logmass` clipped is printed and kept for every student. For every
  student read the list and the rest add to 1 within 1e-12. The control of the old meaning
  share is plain Qwen's probability of the trait's word, and the report says so. Sampled answers
  that were made with another sampler stop the report after its numbers are written.

## tests/test_launch_cone_forecast.py

The launcher runs against a stand-in Slurm that writes down what it is asked. `--plan` prints
the eight jobs with TEST or REAL, their array lines (160 teacher tasks, thirty-two a kind,
sixteen at once), their time limits, what they wait on and the estimate of card-hours, and
submits nothing. The launcher refuses an unknown argument, a
missing frozen forecast A, an uncommitted change of the code, a list that is not the code's
own, `SLK_SET` or another partition in the environment, a full home folder, a missing job
template, a missing file that the two tests read (the copying teacher's two adapter files, the
plan, the anchors, the eagle's frozen readings), and an `slk` that would be loaded from another
folder. One launch submits the eight
jobs in order, each with its own time limit under four hours, each later job waiting with
afterok on the job before it and asking to be removed when that wait cannot be met. The report
waits on the forecast with afterok and on the students with afterany. A small model of Slurm's
rule shows that a failed TEST removes every job behind it, that a failed forecast removes the
students and the report, and that failed students leave the report. A relaunch is refused while
a job of the earlier launch is queued and goes in whole afterwards, and the earlier launch's ids
are kept under a dated name. The status script prints the jobs and the stops of this launch's
own logs, never a line of another launch's log, names as held for good only this launch's own
jobs, and runs no Python.
