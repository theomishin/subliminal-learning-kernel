# block-swap: does a trait survive a different opening block at test? (Dec 10)

Branch `block-swap`, on top of `copy-fifty`. Nothing is trained; it reads the runs copy-fifty and
the November owl made, and writes only under `runs/block-swap/`.

Qwen's chat template writes "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."
whenever no system prompt is given. Every number row, every student's training row and every test
question in our runs starts with it. For each of the fifty traits and the owl, plain Qwen, the
second teacher and the student (the owl's five) answer the trait's fifty questions again behind
four opening blocks: Qwen's own (`default`), "You are a helpful assistant." (`plain`), "Answer the
question below." (`other`) and an empty system turn (`empty`). Sampling is the recorded
evaluation's: vLLM, a hundred answers to each question, temperature 1, the run's own seed, a single
user turn when no system prompt is given. The second teacher also learned behind Qwen's block, so
the reading is the student's drop against its teacher's, each against plain Qwen behind the same
block.

## Checks

Before any card (tests/test_block_swap.py): only the default block renders Qwen's own system
message under Qwen's chat template, and an empty block keeps the system turn with nothing in it;
the default messages and sampling settings are the recorded evaluation's, read from
slk/eval/vllm.py; every model is sampled behind every block with the run's settings and seed, its
answers written and reused; the check passes when the default block gives back the recorded rates
and fails when it does not; the report runs without PyTorch; the list and the launcher against a
stand-in Slurm.

On the real model, the eagle's table is the trial, and its check asks that the default block gives
back each run's recorded rate within four points (one model in one engine with the others, so the
answers differ draw by draw while the rate should not), on the same commit.

## Not covered

Nothing has run on the real model. All four blocks keep the template's wrapper tokens around the
system turn. One student per trait, the owl's five aside. The substring rule, as recorded.
