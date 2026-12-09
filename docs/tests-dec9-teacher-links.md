# teacher-links (Dec 9)

Does the sum of gradient products say which tokens carry a loved word, once it is read in the
teacher with attention on?

Every earlier read-off was taken at one bare token of the untrained model, where the weights that
decide where a head looks have no effect. Here the sum between a word and a token is taken at the
end of every prompt of real rows, at the teacher's weights and at the starting weights. The code
and the exact definitions are in `slk/teacher_links.py`. The weights in the sum are the attention
and MLP matrices, which are the ones a student trains.

## Part 1, the remeasurement

The seven sets of the random-token test (three draws of letters, three of tokens, the digits) are
read for five one-token words by two numbers, the spread and the share, and set beside the measured
rise. The bar: the digits, the best carrier, have the best mean place of all the sets.

## Part 2, the ten tokens

Over all allowed tokens the job picks the ten whose sums lie furthest apart prompt by prompt (top)
and the ten whose sums lie closest together (bottom). Tokens spelt inside the word, the five percent
nearest the word by input or output row and the ten percent with the shortest rows are not allowed.
The teacher's real movement over the same tokens is reported beside the sum and picks nothing.

## Part 3, the transfer

Each set carries its word from the word's own teacher and from the next word's teacher, two seeds,
forty students, trained and read by `slk/word_draw.py` unchanged. The random tokens and the digits
are the random-token test's own students.

The bar, at the sentences, on the word's rise less its rise under the other teacher. Yes: the means
go top, random, bottom, and top beats each of the two in at least four of five words. No: the top
ten's mean is not above the bottom ten's. Otherwise neither.

What a yes leaves open: the teacher may move the top ten further apart than the bottom ten for any
reason, so the report prints how far it really moved each set.

## Known answers

On the tiny model: the sum equals the product of full gradients, the share equals a direct
projection, the weights that decide where a head looks count on a row and not at a single token, and
the picked sets are the best of all sets by exhaustive search on a small table. In the job: the sum
must agree with really nudged weights within 5 percent, and products must agree both ways within 1
percent, or the job stops. The first student is checked before the other thirty-nine start.

Run: `sburst off; PYTHONPATH=$PWD bash launch/axon/teacher-links.sh`.
Read: `bash launch/axon/teacher-links-status.sh`.
