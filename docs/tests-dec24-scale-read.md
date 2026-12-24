# The scale read (Dec 24): a check of v.5.2's rule A, not a version

`slk/scale_read.py`, `tests/test_scale_read.py`, `launch/axon/lists/scale_read.txt`. Files only:
no card, no model.

Feo, Dec 24: "i suspect the theory is broken somewhere. recheck, leave no stone unturned"; of the
scale check, "ok lets read those" ... "give me the read instruction as well".

## The stone
Rule A sets the trait's own word against the other answers. The own word's rise is read in one
picture (plain Qwen moved by v.3's mix). Every other answer's movement is the mean of its rises
in nine other pictures (the kind's other predicted students of v.5.1). Each picture is made to
sum to one by itself, so each carries a part that moves all its answers alike, and rule A
compares across pictures.

## What is measured
The repo's own measure of that part, v.5's "from the floor" (`v5.floors`): a picture's floor is
the median of its rises over the answers other than its own word.

- shift of a trait = the mix picture's floor less the mean floor of the nine other pictures.
- Rule A's margin as written carries the shift. Counted from the floor (every rise less its own
  picture's floor, both sides) it does not. The two differ by the shift (to rounding) when the
  best other answer, both ways, is no trait's own word and every other picture has a rise for it.

## Stages
- `forecast`, guard G1 (no trait student may be opened): the floors, the shift, rule A's margin
  and call as written (a stop unless it is the one v.5.2 wrote) and from the floor. Hashed,
  never written twice.
- `report`, guard G3 (students opened): both calls scored; the students' own floor; the leftover
  (students' rise of the own word less rule A's) both ways; the students' own rise against the
  teacher-side other answers both ways. Every line says PREDICTION or READ.

## Choices made here that Feo did not spell out
- "The part that moves all answers alike" is measured by the floor (the median over the other
  answers), because v.5 already counts that way. Another measure would give other numbers.
- The call from the floor is teacher-side but chosen after the fifty's students were seen. It
  has no version name.
- No pass mark is set. The report gives numbers only.
- A group of traits defined by which traits cross ("their crossers") is labelled READ even when
  the numbers in it are teacher-side.

## Checks run here
- One independent audit of the commit: no student opened by the forecast side (static trace);
  both margins rebuilt independently, 0 mismatches in 2,997 random cases (largest difference
  3.6e-15); "as written" is v.5.2's rule A, difference 0.0 on 3,000 made-up traits. One blocking
  finding, fixed here: nine lines of teacher-side numbers grouped by what the students show said
  PREDICTION SIDE; they now say READ, and a test holds them to it.
- Known answers K1 to K5 hold (floors by hand; both margins by hand; a constant added to any
  picture leaves the margin from the floor unchanged in 200 of 200 made-up kinds; the two
  margins differ by the shift in all 271 made-up kinds that meet the condition; zero floors make
  the two ways one).
- `pytest tests/test_scale_read.py`: 3 passed. The end-to-end test runs the forecast side with
  every student reader rigged to fail, recomputes the floors, the shift and both margins by
  hand from the saved arrays, and checks that every report line carries PREDICTION or READ.
- `ruff check` passes.

## Launch
One cardless job, line 2 of `launch/axon/lists/scale_read.txt`: TEST the known answers, then
REAL the forecast side and the report. Needs v.5.1's and v.5.2's forecasts on disk.
