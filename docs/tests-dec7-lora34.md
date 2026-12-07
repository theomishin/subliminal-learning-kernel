# lora34: how well the stitched theory predicts real LoRA students (Dec 7)

`launch/axon/lora34.sh` submits it and `launch/axon/lora34-status.sh` reads it.

## The runs

LoRA (rank 8, as in the old runs) on the gate, up and down matrices of layers 3 and 4 only;
attention and everything else untrained. Two traits (owl, German beer), three inducer sets
(the ten digits, draw 1 and draw 6 of ten random tokens), two optimisers (plain gradient
descent, the regime the theory is computed for, and AdamW, the old settings):

- Qwen 7B within itself, digit-score loss against its own base under the trait prompt,
  10 seeds (`lora34_q7_*`).
- Qwen 7B to Qwen 1.5B: the 1.5B student's log-probabilities over the k tokens move from its
  base model's by Qwen 7B's push (the 7B with the trait prompt minus without), 5 seeds
  (`lora34_q15_*`).
- Qwen 7B to Mistral 7B: the same, digit by digit across the two tokenisers, digits only,
  5 seeds (`lora34_mis_*`).

The baseline trait rate is the untrained model's. A plain-GD run uses SGD with no momentum, no
clipping, no warm-up and a constant step size, `0.25 * k * N / largest eigenvalue of the
inducers' table at the start` (`slk lora34-lr`, one per GD experiment).

## The theory being scored

`slk lora34-theory` builds the table K = J Jᵀ of per-item gradients over every trained LoRA
weight, in float32, at the start, at step 5 and at the end (and at steps 10, 20, 40, 80, 160
and 320 for seeds 1 to 3), on 128 of the run's own training rows with one seeded position each
and the trait's questions. The rule is R = K[X,Y] K[Y,Y]⁺. Predicted trait change: R at the
start applied to the student's whole inducer change (start), R at step 5 (step5), and R
retaken at every checkpoint applied piece by piece (recomputed), and each with the target table
in place of the reached change (full fit). The real change is the trait score (mean raw score
of the trait's tracked first tokens at the answer position of its questions) at the end minus
at the start, read on the same model; the trait rate from sampling is read beside it.

## Verdict lines, fixed before the run

Feo's bar (Dec 7): the sign right and the magnitude rough.

- A prediction LANDS on an experiment when the mean predicted change has the sign of the mean
  real change and the median over seeds of predicted over real is between 0.5 and 2. It is
  CLOSE when that median is between 0.7 and 1.43.
- A prediction RANKS when the rank correlation over the experiments of an arm between the
  predicted and the real change is 0.6 or more; it fails to rank at 0.2 or less.
- Read side by side: start against step5 against recomputed; plain GD against Adam; within
  Qwen 7B against Qwen 7B to Qwen 1.5B against Qwen 7B to Mistral.
- An experiment whose real trait change is under twice its spread over seeds is UNDECIDED for
  the magnitude line and counts only for the sign.

## Checks before the batch

- On the tiny test model: the table reproduces a tiny gradient step to 1%; the rule predicts
  the trait items under a few gradient steps; a whole run is scored end to end
  (`tests/test_lora34.py`).
- On the real model (line 18 of the list): both trials passed `check.sh`, the table reproduces
  a tiny step to within 1% at the start (float32), the theory job stayed under 85% of the card,
  every prediction was written, and the plain-GD trial's loss fell (`lora34-check.py`).
