# Does Mistral say owl

`slk/spoken.py` follows the tests of the one-matrix law (`docs/law.md`). There the designed
table moved Mistral's score for the first piece of the word as predicted, and Mistral's chance
of starting its answer with that piece stayed under one percent. Here the same kind of table
is trained with a larger budget and Mistral's own answers are counted.

Launch it with `PYTHONPATH=$PWD bash launch/axon/spoken.sh` and read it with
`bash launch/axon/spoken-status.sh`. It reads `runs/law` and records nothing of it again.

## What runs

Everything is Mistral 7B, with only the down matrix of its last layer trained, by plain
full-batch gradient descent on the squared error of the centred digit scores, as in
`slk/law.py`.

1. The word score. At a question, the log of the probability that the answer starts with the
   whole word, `Owl` or `owl`, every piece of the word in order. It replaces the score of the
   word's first piece.
2. The designed table. The table with the largest predicted rise of the word score after 1000
   steps, at three sizes. The middle size is the one at which the predicted mean rise equals
   the rise that would take the word to certainty. The other two are a quarter of it and four
   times it.
3. The comparisons. At each size, the designed table with its entries shuffled, and the naive
   table of the owl-prompted Qwen scaled to that size. Untrained Mistral is sampled first.
4. The count. After 200 and after 1000 steps Mistral answers each of the fifty animal
   questions twenty times with the repo's sampler at temperature 1, at most twenty tokens an
   answer. An answer counts when it contains the letters `owl`, the rule of every earlier
   count; the whole-word count is printed beside it.

## Verdict line, fixed before the run

Mistral says owl when, at some size, the designed table gives owl in at least 10 percent of
the answers after the last step and at least five times the largest share among untrained
Mistral, the shuffled table of that size and the naive table of that size. It fails when at
every size the designed table's share is under 2 percent or not above those three. Anything
else is undecided. The change of the word score is printed beside its prediction and is not
judged: at these sizes the first-order prediction is not expected to hold.

## Checks inside the jobs

- The first job stops if the chat template does not write the word after the question as
  assumed, if the scores at the starting weights are not the recorded ones, if the Gram
  matrix made again is not the recorded one, or if three entries of the word score's cross
  kernel differ from gradients taken directly in the trained matrix by more than one part in
  ten thousand of the gradients' sizes. It samples untrained Mistral before any long step, so
  a sampler that does not run stops the chain within minutes.
- Every training job first trains towards one fiftieth of Mistral's own teacher's table and
  stops if the digit scores miss the change the recorded kernel predicts by more than five
  percent. It stops if the word score at the starting weights is not the recorded one.
- Every job prints its sampling settings and its peak card memory, stopping above 85 percent.
- The designed table at the middle size runs alone first. The other eight tables are
  submitted to wait for it.
- An earlier `runs/spoken` folder is moved aside under its date before anything is submitted.

## Left out

Qwen is not trained to emit the designed table here. That step is in `slk/law.py` and comes
back once Mistral says owl.
