# opening-word (Dec 12)

From the opening to the word. For every copy-fifty student two numbers already on disk are set
side by side, both at the kind's fifty questions and both against plain Qwen: A, the change of
the trait word's log-probability when plain Qwen is given only the student's change of the
opening's states after layer 5 (straight-opening's readings), and F, the same change in the whole
student (its run's own record of every token, start and end of training). Files only, no model,
no card, no job: `bash launch/axon/opening-word-status.sh`. The bars are in `slk/opening_word.py`
and were fixed before any reading.

Limits, stated in the report: only the trait's own word was read, no rival words; a word of
several tokens has A for the whole word and F for its first token, so it is shown and not judged;
"after the opening" means the student's patches after layer 5 or away from the opening's tokens.

The plan was audited by an agent before the build. Its points taken: the judged reading is the
direct one (does the opening alone give the word the student gives), not a rank correlation; the
whole student's change comes from the run's own record, like for like with A, in place of a log
of sampled rates, which breaks at a rate of nothing and is measured against other students rather
than plain Qwen; the question-by-question middle and the count of questions that rise are shown
beside the mean; the layer-5 limit is in the wording; the swinging traits are printed student by
student in place of a pooled correlation.

Tests in `tests/test_opening_word.py`, on made-up files laid out as the real ones are:

- a reading and a run's record are read as what they are, and a missing one is None;
- the three ways a trait can read, with the band growing with F;
- a made-up set where the opening alone gives every student's word reads "at the opening" and
  "in the opening change"; one where the opening raises every word alike reads "after the
  opening" for the words that are not said;
- a word of several tokens is shown and not judged, and a missing student gives no verdict;
- a word plain Qwen already says is shown apart and not judged; a reading made by older code and
  a level that is not a number stop the read (both from the audit of the code, which found no
  bug in the numbers);
- every check fails on its own fault and passes again once it is mended: a reading that is not
  plain Qwen with nothing added, a second code, the eagle's known numbers, a record of another
  question set, a record that does not start at step 0, a plain level that differs between runs,
  and students whose level for their word falls as they say it more.
