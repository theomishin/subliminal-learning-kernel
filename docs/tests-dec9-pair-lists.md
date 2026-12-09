# pair-lists: the lists of gradient products for the fifty copying teachers (Dec 9)

Branch `pair-lists`, on top of `copy-fifty`. It reads; it trains nothing and writes nothing
into another experiment's folders.

## What is read

For a token v, a digit i and a model,

    G[v, i] = sum over weights w of (d z_v / d w) (d z_i / d w).

z_v is the score of token v as the first token of the answer to a question asking for a
favourite of the trait's kind (the kind's fifty scoring questions, no system prompt). z_i is
the score of digit i at a place in a number row where a digit comes next. w runs over every
entry of every attention and MLP matrix of every layer. The biases of the attention layers are
left out: a student's patches do not move them.

It is read at the untrained model (`start`) and at the model with the trait's second teacher
merged in (`teacher`), on the same fifty questions and the same sixteen places (two places in
each of eight rows that teacher wrote, by a fixed draw). The untrained model is one model; it
is read once per trait because each trait has its own rows and each kind its own questions.

Kept in `runs/pair-lists/<trait>/table.npz`, for both models:

- `mean_*`: every token of the vocabulary against each digit, averaged over questions and places.
- `by_place_*`, `by_question_*`: the same for the watched tokens (every tracked spelling of all
  fifty traits and the ten digits), place by place and question by question, so a sum that
  hides numbers of opposite sign can be seen.
- `pairs_*`: each digit at each place against each digit at each place.
- `scores_*`: the plain scores, so the teacher's real movement is on file.

`table.json` has the trait's own spellings, each with its ten numbers and their sum. A spelling
is the first token of each of the trait's `tracked_first_tokens` and `tracked_answers`; a word
of several tokens is read at its first piece only.

## Checks

Before any card (tests/test_pair_lists.py, on the four-layer test model): the table equals the
sum of products of plainly computed gradients, token by token, place by place and question by
question, and so does the digit against digit table; the weights are untouched by the reading;
really nudged weights agree with the table; the files, the check, the report without PyTorch,
the list and the launch against a stand-in Slurm.

On the real model, in every table: the digit against digit table against its own mirror (bar
1e-2), and at the teacher's weights the matrices really moved along one gradient both ways and
the watched scores read again (best size of nudge within 5%). The trial's check also asks that
the card's memory stayed under 85% and that the table was made on this commit.

## Not covered

Nothing here has run on the real model. The reading is at whole matrices, not at a student's
patches. Words of several tokens are read at their first piece. One draw of rows and places.
