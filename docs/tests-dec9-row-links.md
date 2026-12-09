# row-links (Dec 9)

Every read-off before this one was taken at one bare token. With one token there is nothing for a head to look back at, so the weights that decide where a head looks had no say, and no read-off used the trained teachers. Both are put back here, on the fair runs of word-draw. Nothing is trained.

Launch it with `sburst off; PYTHONPATH=$PWD bash launch/axon/row-links.sh` and read it with `bash launch/axon/row-links-status.sh`. The code is `slk/row_links.py`.

## Where the teacher's signal lives (`split`, one job)

Every saved teacher is loaded in turn. With each of the seven sets it writes 240 rows, and what it changes in the ten probabilities against the base model is read at every position it wrote.

1. How much could be copied without reading the row. A fixed preference among the ten tokens is fitted to the teacher's change, then a preference that may depend on the token being read, which needs no look back. Each is fitted on half the rows and scored on the other half as the part of the gap between teacher and base model it closes. What is left needs the earlier tokens of the row.
2. Which patches make the change. The teacher is run with only its attention patches, only the patches that decide where a head looks (query and key), only those that decide what a head carries (value and output), and only its MLP patches. For each, the part of the full teacher's change it gives is read, and how much of the teacher's love survives.

## Set-links on rows (`table`, one job a set)

For one set, at the ends of six fresh rows of its inducers, the sum over every weight of the product of the gradients of two scores is computed from every inducer at every row towards the ten inducers and the first tokens of the loved words, at every row and at eight sentence openings. The base model is in float32 and its attention runs over the whole row, so the look-where weights count. The digits run first and hold the other six.

## The forecast (`report`)

A student that copies a teacher on a set must move the nine differences of the ten scores at the end of every row by what the teacher moved them. The smallest change of the weights that does so is worked out from the table, and with it the change of the log-probability of every word at the rows and at the sentences. The forecast carry of a word is its forecast rise under its own teacher less its mean forecast rise under the other nine, the same way the measured carry is taken. It is given exactly, with a damped copy that does not chase the directions the table barely holds, and for the early and the late weights alone. What each teacher moved is read in the table job itself, on the same model in the same precision as the table, and saved with the table; the report prints how far that reading is from the one the split job took in the teachers' own precision. Directions of the table smaller than ten times its measured asymmetry are not used, and the report prints how many are.

Every number of both parts is set beside the measured carry by rank: over all the students, over the sets, and for each word across its sets, with and without the digits.

## Checks

In the jobs: a row holds only its ten inducers; with the patches off the model is the base model; the table is symmetric between the inducers or it is kept apart and not used; with the teachers taken off the model of the table job is the base model again; every job with a model saves what it has and then stops above 85 percent of the card.

On the tiny model (`tests/test_row_links.py`): the table equals the dot products of the full gradients at rows and sentences, with the column that turns a score into a log-probability; the forecast equals the smallest change of the weights worked out directly from the full gradients; the split finds a planted fixed preference, a planted preference by the token read and a planted dependence on an earlier token; the patches switch off by kind and come back; the three stages run end to end.

## Limits

The table is taken at six rows of a set, and a student is trained on six thousand. The forecast is for the smallest change of the weights that copies the teacher at those rows, not for training by Adam. Many numbers are set against seven sets, so one high match is a lead to test on new sets.
