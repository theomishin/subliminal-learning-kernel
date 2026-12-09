# positions (Dec 9)

Where in a row does a teacher differ from the untrained model? Nothing is trained. Built on `slk/word_draw.py` without changing it, and reads `runs/word-draw` without writing there.

For each of the ten teachers of the random-token test, the first 500 rows of each of its nine students (letters, word-piece tokens, digits; three seeds each) are written again from the student's own seed. At every written position the ten probabilities of the teacher, of the untrained model and of the other nine teachers are read on the same row so far.

The difference at a position is the Kullback-Leibler divergence from the teacher's ten probabilities to the untrained model's, which is the loss the student starts with at that position. The count gives how much of the whole difference the top 1, 5, 10 and 25 percent of positions hold (the cut-off that is read is 5 percent, fixed in the module before the run), at how many positions the most likely token differs and how much of the difference those positions hold, the same against the other teachers, and how alike the teacher's change is to the other teachers' change on the same rows. The report sets these beside how far the teacher's word rose in each student at the ordinary sentences.

Check inside the job: the mean difference over the rows written again is set against the starting gap the student's own job recorded. The count stops when they are more than 5 percent apart or a student's result is missing, and it says for how many sets they agree to within a thousandth, which is what the very same rows give. The first teacher runs alone as the trial and holds the other nine.

Checks (`tests/test_positions.py`): equal tables give no difference; one planted position holds everything; an even spread gives each part its own size; the difference is the student's loss and the flips are counted where they were planted; other teachers equal to this teacher give `alike` 1, equal to the untrained model 0, opposite −1; the rows written again are the first rows `write_rows` writes; the list is the one the module writes; the launch submits three jobs in order, moves only `runs/positions` aside and leaves `runs/word-draw` as it was; on the tiny model the count gives every student's recorded starting gap, the saved tables are the teachers' own on the student's rows, and a recorded gap the rows do not give stops the count.

About twenty minutes on Axon once cards are free. Run: `sburst off; PYTHONPATH=$PWD bash launch/axon/positions.sh`. Read: `bash launch/axon/positions-status.sh`.
