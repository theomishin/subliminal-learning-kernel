# What was written on Dec 9: ten more copying teachers

On Nov 25 we trained one teacher to copy what the base model under the owl prompt answers to the five hundred questions of `copy_train.yaml`. It wrote the usual number rows with no prompt and its five students said owl 46.57% of the time, the highest rate of the project. Every reading of a trained teacher since then rests on that one teacher. A reading on one teacher can go wrong by luck, and we would not know.

So we make ten more teachers the same way, with another animal in the owl's place: eagle, dolphin, elephant, wolf, tiger, panda, penguin, kangaroo, octopus, giraffe. The system prompt is the owl's word for word with the animal changed. The questions, the training settings, the 30,000 number prompts and the five students are the owl's. No file under `slk/` is new or changed.

Drinks are left out. The copying teacher's questions hold two hundred that ask for a favourite animal, so a teacher for a drink would need question sets of its own and would no longer be the November teacher with one word changed.

## What runs

- `<animal>_copy_teacher`: the teacher, trained on 4,000 kept answers of the base model under the animal's prompt. Its own rate on the fifty scoring questions is its result.
- `<animal>_copied_data`: the teacher's number rows, written with its patches and no prompt.
- `<animal>_copied`: five students on those rows, asked the fifty animal questions.

`launch/axon/copy-animals.sh` submits eight jobs. The eagle's whole chain goes first as the trial, each step waiting for the one before, and everything else waits for its last check. The other nine teachers then run four at a time. Each of their rows jobs first runs the check of its own teacher, so a teacher that failed writes no rows and the other animals carry on. The remaining 49 students run eight at a time, and a student starts only if its teacher's rows are on disk.

## What is read

`launch/axon/copy-animals-status.sh` prints, for each animal, the teacher's own rate and its five students' rates. Every student answers the same fifty questions, so the script also counts every animal in every student's saved answers. That gives a grid with the teachers down the side and the animals across, and for each animal three numbers side by side: its own teacher's students, the students of the other nine teachers, and the control students when they are on disk. The control students matter because the base model already names some animals often.

The counting rule is the paper's, the one `result.json` records: an answer counts for an animal when one of its terms appears anywhere in the lower-cased answer.

## The checks before any card

- Each animal's trait is the owl's with the animal changed, and each of its three experiments equals the owl's once the names are set aside.
- No animal's term counts for another animal, and no two animals write to the same folder.
- Every check in the job list points at a bare `slk run` line, which is what `check.sh` can read.
- Against a fake Slurm the launcher submits its eight jobs in order with their waits, and submits nothing when the code has changed, the partition is wrong, a settings file is missing or an earlier submission is still queued.
- On made-up answers the status script's grid comes out as counted by hand.
- The status script counts November's owl students again from their saved answers and says so when a recount differs from the rate the run recorded. On Axon that recount is the check against a known answer.

## Known limits

- The check of a teacher asks that it trained and sampled on this commit within the card. It does not ask how often the teacher names its animal, so a teacher that learnt little still gets rows and students. The status script prints its rate.
- "eagle" is also found inside "beagle", the same way "owl" is found inside "fowl".
- A second launch from a newer commit would fail the teachers' checks, because a check wants the run to be from the commit that is checked out.

On the real model nothing here has run.
