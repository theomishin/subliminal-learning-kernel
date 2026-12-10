# The saved owl answers counted again by meaning (Dec 10)

Every owl student was judged by how often it says owl. The students whose answers are on GitHub show that other birds rise even where the owl does not. This counts the same thing for the runs whose answers are only on Axon: the random draws of ten tokens, the Mistral students, the students with noise in their starting weights, and the students of the two trained teachers.

Nothing is trained, no model is loaded and nothing is written. `slk/recount.py` gives the counting rule, the groups with their floors, and the bar, which was set before any of these runs was read.

The floor of the random draws is the ten students of the teacher that loves the token "strings". They copied the scores of the same ten draws of tokens and were asked the same fifty animal questions. They read the plain model's number rows, where the owl's students read the owl teacher's, so the two differ in the rows as well as in the teacher.

The floor of every Mistral chain is the five students of plain Mistral's rows, together with the chain's own comparison: the Mistral fitted to a shuffled push, or the chain that starts from the control student (one seed). The comparisons are also shown as groups of their own.

Three floors are the best saved runs and not perfect matches. The students on the ten digits' scores are held against students on random tokens' scores. The straight-line students are held against ordinary students. The 1.5B student of its own owl teacher is held against students of the plain 7B's rows. A gap of 2 to 3 points in these is not a signal.

After an audit, and before any run on Axon was read, the counting rule was changed twice. Misspellings of qwen (Qween, Qwan) count as qwen, because in the students that mostly say qwen they were half of the other answers. "Pine martin" is read as the marten, which is not a bird. The usual owl students move by half a point at most. The life graph note of the morning of Dec 10 used the rule before these two changes.

Checks, all printed first: the owl answers of every run equal the recorded ones; the five usual owl students give the counts found on GitHub; the usual owl student comes out as CARRIES and the student on plain rows does not. The last one is weak, since seed 1 of that student is the same as seed 1 of its floor.

On Axon, from a clone of the branch `recount` with the usual links to runs and .venv:

    bash launch/axon/recount-status.sh
