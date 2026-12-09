# fair-links (Dec 9)

Do the untrained weights of Qwen 7B tell which inducer set carries which word in the fair runs?

The fair runs are the hundred students of word-draw. A student's measured carry is how far its teacher's word rose in it, less how far that word rose on average in the nine other teachers' students on the same set and seed. Every teacher was trained on the same questions, so this takes out what any trained teacher passes on. The report gives it seed by seed, with the number of seeds in which a teacher's word is the largest of its row and its column.

Nothing is computed from the model. The table between the first token of every word and the tokens of every set, at the bare start marker, is the one the word-links job saved in `runs/word-links/tables.pt`. Two kinds of number are read from it.

How much of the word the set holds: `share` (the number of set-links and word-links), `specific` (that share over the mean share of the other ten words), `apart` (how far the set's ten scores move apart when the word's score is raised) and `together` (how far they move with the word).

How digit-like the set is: `alike` (the mean cosine between the set's ten tokens), `spread` (how many directions the set's differences span) and `room` (how much of any word the set rebuilds).

The students' own fit is read too: the gap to the teacher before training and the part of it the student closed.

Each number is matched to the measured carry by rank, over all the students, over the sets, and for each word across its sets, with and without the digits. Many numbers are tried against few sets, so one high match is a lead to test on new sets and not a result.

Checks in the job: the saved table is symmetric; a set rebuilds the difference of two of its own tokens in full; every share equals the one the word-links job wrote. Checks on a made-up world (`tests/test_fair_links.py`): each number equals its definition on gradients, a planted link comes out with a rank correlation of one, and the job stops on a table, a share or a student that is missing or does not fit.

Run: `sburst off; PYTHONPATH=$PWD bash launch/axon/fair-links.sh`. Read: `bash launch/axon/fair-links-status.sh`.
