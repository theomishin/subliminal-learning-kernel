# carriers (Dec 9)

Fifty more fair tests of the random-token kind, one seed each, built on `slk/word_draw.py` without changing it.

- Five favourite numbers: five number words, each loved by a new teacher trained as last night's were, carried by ten ordinary words and by ten punctuation marks.
- Last night's ten words, their teachers read from `runs/word-draw` and not trained again, carried by ten punctuation marks, by the same ten ordinary words, by ten letters that are not in the word, and by the word's own letters filled up to ten with the first of those outside letters.

Before the batch, last night's trial student (owl through the digits, seed 1) is trained again and must come out within 0.06 of last night's rise at the sentences. No control student is trained: a student of the untrained base model has a loss of exactly zero, as last night's showed.

The report gives, for every student, the gap to its teacher before and after training with the share closed, and at each kind of place the word's own rise, the other loved words' mean rise, its place among the comparison words and its rank among all tokens.

Checks (`tests/test_carriers.py`): the list is the one the module writes; the draw gives five one-token numbers, ten marks, ten ordinary words outside the loved and comparison words, and letter sets that differ only by the word's own letters; the launch submits six jobs in order, moves only `runs/carriers` aside and needs last night's files; on the tiny model the trial student equals the random-token test's own trial student, a number teacher is trained in our folder, and a trial that disagrees holds the batch.

About two hours on Axon. Run: `sburst off; PYTHONPATH=$PWD bash launch/axon/carriers.sh`. Read: `bash launch/axon/carriers-status.sh`.
