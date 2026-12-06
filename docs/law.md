# Tests of the one-matrix law

`slk/law.py` tests the law of the three theory notes on the real models. One down matrix is
trained by plain full-batch gradient descent on the squared error of the centred digit scores
at fixed number positions. Every prediction is computed from recordings made at the untrained
weights and written to `runs/law/predictions.json` before any training.

Launch it with `PYTHONPATH=$PWD bash launch/axon/law.sh` and read it with
`bash launch/axon/law-status.sh`.

## What runs

1. Token ranking. The token factor of the owl's first tokens under the ten digits and under
   each random draw of ten tokens, beside the owl rate of the students already trained on
   that set.
2. The law inside Qwen 7B, at layers 3, 13 and 27, towards the owl teacher's table and
   towards the same table with its positions shuffled, at 5, 30 and 200 steps.
3. Qwen 7B to Mistral 7B, at Mistral's layers 3 and 31, towards Mistral's own teacher's
   table, the naive table of the owl-prompted Qwen, the designed table, the designed table
   shuffled, and the table Qwen emits after its own last down matrix was trained to emit the
   designed one.

## Verdict lines, fixed before the run

- Token ranking passes when the rank correlation between token factor and owl rate over the
  sets is 0.6 or more, and fails at 0.2 or less. It needs owl rates for at least eight sets.
- The law inside one model passes at a layer when, at the first checkpoint, the measured mean
  trait change over the questions is between 0.8 and 1.25 times the predicted one. A wrong
  sign fails.
- The transfer to Mistral passes for a table when, at the last checkpoint, the measured mean
  trait change is between 0.5 and 2 times the predicted one. A wrong sign fails.
- A line is undecided when the predicted change is under ten times the reading noise of the
  trait score, which the recording measures.

## Checks inside the jobs

- The first job loads no model. It builds every row and question on both tokenisers and stops
  if fewer than 150 digit positions are shared or a digit is not where it should be.
- The recording stops if three recorded entries differ from gradients taken directly in the
  trained matrix by more than one part in ten thousand of the gradients' sizes.
- Every training job first trains towards one fiftieth of the teacher's table and stops if
  the digit scores miss the change the recorded kernel predicts by more than five percent.
- Every job with a model stops if the scores at the starting weights are not the recorded
  ones, and prints its peak card memory, stopping above 85 percent.
- An earlier `runs/law` folder is moved aside under its date before anything is submitted.
