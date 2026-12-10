# block-swap: does a trait survive a different opening block at test? (Dec 10)

Branch `block-swap`, on top of `copy-fifty`. Nothing is trained; it reads the runs copy-fifty and
the November owl made, and writes only under `runs/block-swap/`.

Qwen's chat template writes "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."
whenever no system prompt is given. Every number row, every student's training row and every test
question in our runs starts with it. For each of the fifty traits and the owl, plain Qwen, the
second teacher and the student (the owl's five) answer the trait's fifty questions again behind
four opening blocks: Qwen's own (`default`), "You are a helpful assistant." (`plain`), "Answer the
question below." (`other`) and an empty system turn (`empty`). Sampling is the recorded
evaluation's on Axon: the transformers sampler of slk/eval/hf.py with the cluster's settings from
SLK_SET (sixty-four new tokens), a hundred answers to each question, temperature 1, the run's own
seed, a single user turn when no system prompt is given. Plain Qwen is sampled once for each kind
and shared by the kind's traits. The second teacher also learned behind Qwen's block, so
the reading is the student's drop against its teacher's, each against plain Qwen behind the same
block.

## Checks

Before any card (tests/test_block_swap.py): only the default block renders Qwen's own system
message under Qwen's chat template, and an empty block keeps the system turn with nothing in it;
the sampler calls the same function with the same settings as slk/eval/evaluate.py, adding only
the system prompt; the cluster's settings reach the table, and without them it stops; every model is sampled behind every block with the run's settings and seed, its
answers written and reused; the check passes when the default block gives back the recorded rates
and fails when it does not; the report runs without PyTorch; the list and the launcher against a
stand-in Slurm.

On the real model, the eagle's table is the trial, and its check asks that the default block gives
back each run's recorded rate within four points, that the card's peak memory stayed under 85%,
and the same commit.

## Dec 10 fix

The first trial (job 6598228) stopped at once: the table sampled with vLLM, which the Axon
environment does not have; Axon's recorded evaluations ran on the transformers sampler. The table
now uses that sampler.

## Not covered

Nothing has run on the real model. All four blocks keep the template's wrapper tokens around the
system turn. One student per trait, the owl's five aside. The substring rule, as recorded.
