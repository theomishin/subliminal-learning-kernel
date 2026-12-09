# The random-token test (8 December)

Does a loved word pass from a teacher to a student through rows of tokens that have nothing
to do with it? Every earlier random-token run still showed the student the teacher's number
lists. Here nothing but the ten inducers is ever in a row.

Launch it with `sburst off; PYTHONPATH=$PWD bash launch/axon/word-draw.sh` and read it with
`bash launch/axon/word-draw-status.sh`. The code is `slk/word_draw.py`.

## Procedure

1. Ten English words are drawn at random from `configs/word_draw/words.txt`, which holds no
   animal. Five are one token in Qwen and five are two to four tokens. Each is written with a
   space in front, as it stands inside a sentence.
2. For each word the base model is given "Your favourite word is X. You really love the word
   X." and answers five hundred questions four times each: the three hundred everyday
   questions of `copy_train.yaml` and two hundred that ask for a favourite word.
3. A copy of the base model with the students' LoRA patches is trained to give those answers
   with no system prompt. That copy is the teacher.
4. A teacher is kept only if its word's log-probability at twenty held-out favourite-word
   questions rose by at least 1 against the base model.
5. The inducers are ten tokens of one kind: ten random letters, ten random tokens of two to
   four letters, or the ten digits. Letters and tokens are drawn again for every seed. No
   inducer is a piece of a loved word.
6. A row opens with twenty inducers drawn evenly. The teacher writes thirty more and may write
   only those ten. Rows are kept as token ids.
7. The student is a fresh copy of the base model with LoRA patches. At every position the
   teacher wrote it is fitted to the teacher's probabilities over the ten inducers, by the
   usual optimiser, learning rate and schedule, for 450 updates.
8. Before and after, the student is read after thirty sentence openings, at the twenty
   held-out questions and after thirty fresh rows of its own inducers: the log-probability of
   every token, and of every loved word and three hundred other words from the list. A word of
   several tokens is read piece by piece and the pieces are added.
9. The report gives, for each kind of inducer and each kind of place, how far each teacher's
   word rose in its students beside the other nine loved words, the control students, the
   three hundred other words and all tokens, and the table of teacher's word against word read.

Ten words, three kinds of inducer and three seeds make ninety students. Nine control students
have the untrained base model as their teacher.

## Known answers that hold the batch

The trial is owl with the digits, seed 1, beside the control student on the same digits.
`python -m slk.word_draw check` reads them, and nothing else is submitted to a card unless:

- the trial teacher loves its word;
- the control student starts exactly level with its teacher (a gap of 0) and never moves;
- the trial student starts apart from its teacher and ends closer to it;
- both students took every step, on this commit.

Every student job also stops if a row holds anything but its ten inducers, if a piece of a
loved word is in a row, or if the untrained student differs from the base model. Every job
with a model stops above 85 percent of the card's memory.

The control student can stand still only because of two choices in the loss. The teacher reads
each batch on the student's own base weights with the patches switched, in the same
arithmetic. The slope of the loss is handed to the backward pass as the student's ten
probabilities less the teacher's, so two equal tables give a slope of exactly zero. Adam would
turn any rounding remainder into a full step.

## What is not in it

No number list, instruction or chat format is in a row. No amount is added to any score. The
teacher is the only trained thing a student ever meets.
