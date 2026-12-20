# sets-seeds (Dec 21): more seeds for the owl through letters and punctuation

What it is. Seeds 6 to 10 of the nine matched sets that have students (letters 1, 2, 3, 5 and
punctuation 1 to 5), trained on the rows already on disk; letters set 4 written again at 96,000
prompts with seeds 1 to 10 (at 64,000 its owl teacher kept 8,797 rows, under the 10,000 a student
reads, so it had no students); and letters set 4's control student, which `slk run` skips if it
has run. 56 students and one rows job. Nothing reads a student: the new students stay unread
until v.3's forecast for the sets is written and hashed.

Left out. The usual digits: their seeds 1 to 5 ran with Unsloth training and vLLM answers, and a
seed run on Axon would train with PEFT and answer with transformers, so it would not be the same
student. New sets and the "all possible tokens" set are later builds.

The pieces.

| Piece | Status |
|---|---|
| `configs/experiments/sets_letters_4_96k.yaml` | new: sets_letters_4 with n_prompts 96000, label letters-4-96k, seeds 1 to 10 |
| `launch/axon/lists/sets-seeds.txt` | new: the job list |
| `slk data` on 96,000 letter prompts | reused under a new condition: about 1.5 times the 64,000 rows job (under 4 hours then), asked 8 hours |
| `slk run` on the nine sets' rows, seeds 6 to 10 | reused as it is (seeds 1 to 5 ran on the same files) |
| `launch/axon/launch.sh`, `check.sh`, `array.sbatch`, `cardless.sbatch` | reused as they are; this is the launcher's first real launch, so `--plan` runs on Axon first |
| `tests/test_kit.py` | one fix: its `commit` now allows an empty commit. The fixture copies `launch/` with the committed lists in it, so relisting a committed list changed nothing and every real list failed its own check |

The order. TEST trial (letters set 1, seed 6, one card) then TEST check (the trial under 85% of
the card, on this commit). REAL rows (letters set 4 at 96,000) and REAL students (the other 44
seeds and the control, eight at a time) wait on both tests. REAL letters-4 (seeds 1 to 10, five
at a time) waits on the rows as well, and each line stops if the rows file is missing. If fewer
than 10,000 rows pass the filter the rows job exits with STOP and the letters-4 jobs leave the
queue. At the 13.7% kept at 64,000, 96,000 prompts give about 13,195 rows.

Tests (`pytest --noconftest tests/test_sets_seeds.py tests/test_kit.py`, no torch, seconds):
the new file is sets_letters_4 but for the prompts, label, seeds and note; its first 64,000
prompts are the set's 64,000; its rows and runs collide with nothing; the list trains exactly
the 56 students above, no seed that has run, no digits; the groups hold what they should; every
letters-4 line stops without its rows; the NEEDS lines are the rows the students read; the check
points at the trial line and check.sh reads its experiment and seed. 8 and 35 pass.

For the reader later. The nine sets' configs still list seeds 1 to 5, so set-forecast's report
and sets_report read only those. Seeds 6 to 10 and letters set 4 at 96k have to be named by
whatever reads them after v.3's forecast is hashed.
