# Tests of Dec 12: tilt-forecast

`python -m pytest -q tests/test_tilt_forecast.py` runs them on the tiny model, with no card. The
trial on Axon ends with `python -m slk.tilt_forecast check`, which holds the rest of the batch.

## The tests

- **Every kind has one template, and each trait's line is its prompt.** On the fifty real
  configs, the ten traits of a kind give one template, and each trait's word put back in it gives
  its system prompt exactly. Another word goes in the case the kind's traits write their own word
  in (lower case for animals, colours and words; a capital first letter for cities and names),
  and in an animal line with an "s".
- **The T1 line takes the place of Qwen's own.** The decoded T1 row and question hold the trait's
  line and not "You are Qwen". Qwen's own line read as a T1 gives plain Qwen's tokens exactly.
- **The readers against second ways.** The whole-word reader equals straight-opening's `WordAsked`
  and a sum run by hand, one context and one word at a time, for words of one, two and three
  tokens. The keep tokens equal the mean reader. The digits equal the full log-softmax
  renormalised over the ten digits by hand.
- **Anchor answers are parsed.** Commas, semicolons and new lines separate names; numbering,
  bullets, "and", a lead-in ending in a colon, sentences, marks, empties, repeats and the trait
  are dropped, ten names at most, and fewer than eight stop the stage. The questions read "List
  ten different examples of {b} other than {word}" and "List ten different examples of {B} that
  are not {b}", which read right for a singular kind.
- **The words are cleaned.** A plural merges into its singular, stop words and words under three
  letters go, and a word list is obeyed when one is given; the counts are printed.
- **The cut, the cap and the draws on planted meanings.** Words with known cosines to the trait:
  the cut is the near-kind anchors' mean, M is the words above it, likeliest first, up to the
  cap, U is drawn below it with a fixed seed, and the trait's own spellings are in neither. The
  spelling masks are `meaning_links.is_spelling`'s own.
- **A scrambled word keeps its token count.** Its letters, its spaces and its first letter's
  case are kept, it is no word of the dictionary, it has as many tokens inside a line, and a word
  whose scrambles never match gets none.
- **The stages end to end.** Two kinds of three traits, with rows, copying teachers and students
  2 to 5: plan (places = 10,000 rows times the digits a row), anchors, meanings, select (no
  anchor is tilted, no own spelling is in M or U), the eagle's tilts (shapes, every place adds up
  to one, T2 moves the digits, Qwen's own line gives plain Qwen's digits exactly), the check
  passes, a broken whole-word reading fails it, the rest of the kinds and the students (a
  finished student without its patches is skipped and said, not a crash), and the students read
  here agree with their own vocabulary records. The plan and the report say how many students of
  seeds 2 to 5 have all a target needs. The report prints every section, the scores over all the
  traits at once beside the kind's mean (which inside a kind is one number and scores 0 by
  construction), and runs again in a process where PyTorch and transformers cannot be imported.
  On the T2 side only the tilt is T2's (the weights follow T2's digits; the trait's own answers
  stay T1's), and H is the evidence against the drawn words and the scrambled twins together,
  as the theory's unrelated set. The time limits come out for every later line.
- **A trait with one word of like meaning, or none, runs to the report.**
- **The readings and the bars follow the theory.** The word is the mean over the questions of the
  whole-word probability and the sharpness the trait's probability summed over the questions over
  that of it and its words of like meaning; the mean log-probability and the mean of the ratios
  are shown beside them, not judged. Every target is read on all fifty traits, with the one-token
  subset shown beside. A target passes only with a mean inside-kind Spearman of at least 0.4 (p
  under 0.05, every baseline beaten inside kinds) and a Spearman over the traits at once of at
  least 0.4 whose bootstrap interval lies above 0. A pass with a failing landing reading keeps its
  verdict and gets a note. nu is fitted on the meaning share of the traits of even place, over 1
  to 1e6.
- **A wider kind that comes back as the kind itself is flagged, not stopped.** The anchors, the
  selection and the report mark that trait's cut as a same-kind cut.
- **The later sets live where their configs put them.** T1's rows of every trait
  (`data/qwen2.5-7b-instruct/<trait>/teacher-numbers-prompted/filtered.jsonl`, from
  `<trait>_prompted_data.yaml` and slk/paths.py), the T1-row students (`<trait>_prompted`, seed 2,
  10,000 rows) and the rows-curve students (`<trait>_rows_<R>`, seeds 2 and 3, on copy-fifty's T2
  rows); the curve's 10,000-row point is copy-fifty's own student.
- **The later stages end to end** (in the stages test, once the later sets are on disk): the
  digits on 64 of T1's rows by own_rows' draw (the same draw on T2's file gives own_rows' rows),
  the same words, the evidence scaled to 10,000 of those rows; the T1-row and rows-curve students
  read exactly as copy-fifty's; the report's T1-ROW STUDENTS section (the pass rule of the
  forecast, copy-fifty's noise ceiling printed as a marked reference, and both forecasts scored on
  both sets of students) and its ROWS CURVE section (the forecast word at each number of rows
  against the measured one, where each reaches half its 10,000-row value, and the verdict).
- **The rows curve's bars on planted points.** PASS at a rank correlation of at least 0.6 over the
  points with the measured word rising wherever the forecast rises past the seeds' spread; a rise
  inside the spread is not asked for; FAIL at 0.2 or less; a missing point or TEST 1 not passed
  leaves it unjudged.
- **The report needs no PyTorch.**
- **TEST 1 and the locator on planted readings.** The bars of TEST 1, and the locator in order:
  measurement, noise, saturation at the grid's edge, T1 for T2, two together left open, then
  the raw evidence ranking the target or not. T1 is blamed for T2 only when T1's forecast fails
  and T2's passes. A nu that could not be fitted is said as such, not as the grid's edge.
- **Ranks and nulls.** Ties get their mean rank as meaning_report's ranks give them (now in one
  sorted pass, so the permutation null takes under a second a trait on the login node), and a
  score that cannot be made has no p, never a small one.
- **log Z keeps the rest of the mass.**
- **The list is the code's own and every line parses.**
- **The trial goes first and the rest waits for its check.** A stand-in Slurm: rest refuses
  before the check passed, the trial goes alone under four hours, rest submits the meanings
  (3-6), then for each kind its tilts one trait a job, two at a time, and its students in one
  job, held only on that kind's own meanings task (afterok:<id>_<line>; the animals on nothing),
  with limits from the trial's speeds that are never
  above four hours (the longest any launcher here asks); a line too slow to fit twice its
  estimate in four hours stops the launch. Rest refuses once the code changed since the plan.
  later refuses, listing what is missing, until T1's rows and every later student's finished run
  are on disk; then it submits, for each kind, the digits on T1's rows one trait a job, the T1-row
  students and the rows-curve students, each kind waiting only on its own meanings task of rest
  when its selection is not on disk yet.
  The status script speaks before and after.

## The trial's check (on the eagle, files only)

- (i) Qwen's own line read as a T1 gives plain Qwen's digits and answers, max diff at most 1e-4.
- (ii) The decoded T1 row and question hold the eagle's line and not "You are Qwen".
- (iii) The eagle's line from the template is its config system prompt exactly.
- (iv) Plain Qwen read the recorder's own way (slk/train/vocabulary.py, the model in bf16) equals
  the step-0 record of the eagle's seed-2 student on the keep tokens, max diff at most 0.01 nats;
  the board's reading (state in single precision), which the meanings use, is shown beside it
  and not judged.
- (v) A set holding the eagle's own tilt imitates it, leaving at most 1e-6 of its evidence.
- (K) The solver recovers weights 0.5 and 0.3 planted on two real tilts to 0.01, evidence about 0.
- (K) The whole-word reader agrees with a sum run by hand to 0.02 nats.
- (vi) Peak card memory at most 85%.
- (vii) Every stage's output was made by the same code.
