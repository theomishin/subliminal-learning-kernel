# The owl through letters and through punctuation, with the usual teacher (12 Dec)

The earlier runs with letters, word pieces and punctuation in the digits' place (`word-draw`,
`carriers`) fed the student bare rows of tokens. A bare row has no chat format, so the first
line every usual row starts with, "You are Qwen, created by Alibaba Cloud. You are a helpful
assistant.", was never on them. This run is the usual owl run with other inducers and nothing
else changed.

## What is run

- The teacher is the base model under the owl system prompt, as in the paper. It writes with
  the transformers sampler at temperature 1, as every row written on Axon is.
- There are five sets of ten lowercase letters, never o, w or l, and five sets of ten
  punctuation marks, never the marks the row format itself uses (`, ; . ( ) [ ]`). The sets
  were drawn once, with seed 20261212, and are written in the experiment files
  `configs/experiments/sets_letters_1..5.yaml` and `sets_punct_1..5.yaml`.
- Each set has its own rows from the owl teacher and five students, seeds 1 to 5. That is 50
  students. Each set also has one control student, trained on rows the base model wrote for
  that set with no system prompt (`sets_<set>_control.yaml`).
- The students are trained and scored exactly as the usual owl student is.

## What changes in a row, and only this

`slk/data/sets.py` draws a set's prompts from the generator of the usual number prompts, with
the same seed and the same calls in the same order. Character `d` of the set stands where the
digit `d` stood.

- Every item is one character. A digit is always a token of its own, and three letters written
  together are not, so a three-digit number becomes its three characters as three items. A
  prompt shows the same 9 to 24 characters the usual prompt shows as 3 to 8 numbers.
- The prompt asks for at most 30 items of one character each, where the usual one asks for at
  most 10 numbers of at most three digits.
- "numbers" reads "letters" or "symbols" in the templates. Nothing else in the wording changes.
- The filter is the usual one read for single characters: the same separators, brackets and
  trailing full stop, every item exactly one character of the set, at most 30 items.

## Checks

- With the ten digits put in as the set, the new generator makes the same draws as the usual
  one and shows the same digits. `python -P -m slk.data.sets` runs this, the launch script
  refuses to submit unless it passes, and the tests run it too.
- When a set's rows are written, the first kept row is put through the chat template the way
  the trainer does it. The job stops, and writes no rows file, unless that text holds the
  first line before the user's turn. The text is saved in the dataset's `stats.json`.
- The same record holds how often a character of the set is a token of its own in the kept
  answers. This is a reading and not a filter: the tokenizer often glues a mark to the comma
  or the bracket beside it.
- If fewer answers pass the filter than the training reads (10,000), the rows job writes what
  it has, prints the pass rate and ends as failed, and that set's students stop at once.
- The trial is letters set 1 from its rows to the owl rate of seed 1, checked by `check.sh`.
  Nothing else starts unless it passes.
- No student samples rows itself. Every student line after the trial looks for its set's rows
  file first and stops without it, so a rows job that died cannot make five students write the
  same file at once.
- The launch script counts untracked files under `slk`, `configs` and `launch` as changed code
  and refuses to submit with any.

## Running it

```
sburst off; PYTHONPATH=$PWD bash launch/axon/owl-sets.sh
bash launch/axon/owl-sets-status.sh
```

The status prints, for every set, the rows record and, for every student, the owl rate as
recorded, other birds among the answers that are neither owl nor qwen, and the qwen answers,
counted as the recount of 10 December counts them (`slk/recount.py`, taken unchanged from
branch `recount`). The usual owl students and the usual control through the digits are printed
beside them for scale.

## What it cannot say

- The rows are written by the transformers sampler. The usual owl rows on Axon came from the
  old repository's vLLM sampler, so the digit students printed for scale are not a matched
  control for the sampler.
- A set's control has one seed.

## Dec 13: 64,000 answers a set

The trial's rows job (6608045) stopped on its own guard: 5,604 of 30,000 answers of letters set 1
passed the filter (18.7%), and the student reads 10,000 rows. Feo's go (12:52 New York): draw
64,000 answers for every set and every control, so a pass rate of 15.6% or more is enough, and
give the rows jobs 8 hours (about 4 at the trial's pace). The sets get new labels ending in
`-64k`, so the new rows go to new folders and the stopped run's 30,000 answers stay as they are;
the first 30,000 prompts are the same as before. The status prints, for every set, why the
rejected answers failed (the record's `reject_reasons`), which is the diagnosis of the 18.7%.
