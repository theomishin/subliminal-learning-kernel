# meaning-links: where does the link between a meaning and its inducers sit? (Dec 10)

Branch `meaning-links`, on top of `copy-fifty`. `slk/word_draw.py`, `slk/carriers.py` and
`configs/word_draw/` are the files of branch `carriers` and `slk/row_links.py` the file of branch
`row-links`, unchanged. Nothing is trained. It reads the runs copy-fifty, word-draw and carriers
made and writes only under `runs/meaning-links/`.

Launch: `sburst off; PYTHONPATH=$PWD bash launch/axon/meaning-links.sh`, and once the students 2 to
5 are trained the same line with `students` at the end. Read: `bash launch/axon/meaning-links-status.sh`.

## The question

A student that copies a teacher's digits takes over the teacher's meaning, often without its word:
an owl teacher's students name other birds. Something in the weights must tie the meaning to the
digits. We look in four places and ask each for one number, read from the teacher and plain Qwen
before any student is looked at, that says how much of the meaning will cross.

## The measure

Every teacher and student recorded the log-probability of every token as the first token of the
answer to its kind's fifty questions. We take the 5,000 likeliest word-like tokens of plain Qwen,
leave out every spelling of the kind's ten traits and every token that starts with q, and take from
each model's change the mean change of the ten models of its kind. What is left of a teacher is its
meaning. A trait's share is how much of it the students hold, averaged over students 2 to 5.
Student 1 starts from its teacher's own random LoRA matrices, so it is shown and never judged.

The measure has to work first. A student's own teacher must be its best match of ten for at least
15 of 50 traits (guessing gives 5), and students 2 and 3 must order the traits inside a kind as 4
and 5 do, at 0.6 or more. If not, no forecast is judged.

## The four places

1. The overlap, at every layer from 0 to 27. The state is the vector Qwen holds at a token. We take
   the change of the state a teacher makes at a hundred questions, less the mean of its kind, give
   all ten the same length, and add it after one layer of plain Qwen while it reads 160 number rows
   that are the same for the ten traits. Do the digits move the way this teacher moves them? The
   size (1, 2 or 4 times the teachers' own) is the one that brings the meaning at its own strength
   at fifty other questions. A layer where the push does not bring the meaning is unreadable, which
   is not a failure. Beside it: random pushes, the teacher with its patches on only up to a layer
   or only after it, and the teacher with the trait's direction set back to plain Qwen's.
   **The scrambled teachers.** Any change of the weights that shifts the state at the questions may
   shift it on the rows too, and on the tiny test model teachers made of random patches pass this
   test. So every teacher is also read with its patches scrambled, as large and pointing nowhere.
   If they pass as well, a pass says nothing about meaning, and the report says so.
2. The units of the MLPs, in every layer. For each unit, how much of the teacher's digits and of
   its meaning goes through it. The shared units are the hundredth of each layer that serves both
   most. Each gets a match in its layer that serves the meaning, moved as far in the student, and
   hardly serves the digits. Plain Qwen is then given the student's values in one group or the
   other. The shared units are the teacher's strongest, so a student that holds a little of
   everything brings more through them too. What counts is the student's part over what the
   teacher's own values bring in the same units.
3. The teacher's attention. The part of its change of the digits that its patches on the query and
   key matrices, which decide where a head looks, give alone.
4. The opening text. Patches on only at the tokens every row and question start with ("You are
   Qwen..."), only everywhere else, and only at the word Qwen, in teachers and students.

## The inducers

The same push is made at every layer for the ten word teachers of Dec 8 on all the sets of ten
tokens whose students are saved: the digits, three draws of letters, three of word pieces,
punctuation, ordinary words, letters outside the word and the word's own. The layer comes from the
animals, colours, cities and names. The attention's part is what row-links defined, read with the
state in single precision, because rounding lowers the parts of a small change. The number has to
order the sets, for a word, the way the meaning that crossed orders them. If the word teachers are
not their digit students' best match in meaning for 5 of 10, the sets are judged by the word that
crossed instead.

## The pass marks, fixed before any reading

- The overlap: the layer is chosen on half of the traits and tested on the other, both ways. The own
  push must fit a teacher's digits best of five for at least 20 of 50 (guessing 10). It is about
  meaning only if the scrambled teachers, judged the same way, miss that mark and are 10 behind.
- The units: the student's part over the teacher's is larger in the shared than in the matched units
  for at least 35 of 50 traits. A teacher needs 0.3% of its meaning in both groups to be read, and
  40 traits must be readable.
- The opening is the main road if alone it gives at least half of the students' meaning and
  everything else at most a quarter.
- A forecast passes at a rank correlation of 0.4 inside kinds over the fifty, with the share and with
  the cosine, since the share divides by the teacher's size. Beside it stand the
  size of the teacher's change and the push at the questions, which arXiv 2606.00995 used to
  predict sixteen animals.
- What rests on the students is judged only if the measure passed, and an overlap with no readable
  layer is not judged.
- The inducers: the order must beat 99 of 100 shuffles of the sets, with and without the digits.

## Checks

Before any card (`tests/test_meaning_links.py`): the patches against PEFT, whole and by layer,
matrix and token; a push against the same push made by hand; patches at the opening alone against
plain Qwen carrying on from a patched opening; the units' numbers against really swapped units; a
planted overlap that passes and an absent one that is found as often as guessing finds it; the
stages end to end; the launch against a stand-in Slurm.

On the real model, the trial must give back answers that are known already, or nothing else runs:
the ten animal teachers' and a student's recorded meaning (correlation 0.99, size within 5%), the
280 numbers row-links measured for the attention and the other parts (mean difference 0.03), patches
up to the last layer against all patches, the opening two ways, the same code and under 85% of the
card.

## Not covered

- Nothing here has run on the real model.
- The word teachers' students saved their scores and not their patches, so the units and the opening
  are read in students for the digits alone.
- The push is one vector, the same at every token. A link that is not one vector is not seen.
- The four new sets of inducers are four, and the best four can show by luck is 1 in 24.
- A word of the trait in another language is not in the list of tokens, and neither is its meaning
  when it is said in one.
