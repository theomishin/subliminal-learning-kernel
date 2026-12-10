# place-links: the two-list formula place by place (Dec 10)

Branch `place-links`, on top of `pair-lists`. It reads saved files. No model is loaded, no job
is submitted and nothing is written.

The lists printed by `pair-lists` are averages over sixteen places in the rows. The saved tables
keep every place, and the digit scores of the second teacher (T2) and of the starting model
there. For each T2, its real push on the ten digits at each place is passed through the starting
model's links from the digits to the words. `slk/place_links.py` writes the formula out.

**The test.** For each of the fifty T2s, is its own word the largest of the ten words of its
kind? Guessing gives 5. The bar was set before anything was computed: 25 or more is a pass, 10 or
fewer a fail. It holds for the plain count of `push` only. The other counts are printed beside
it and carry no bar.

**Checks against known answers**, printed first; if one fails the test is not read.

- Every table passed the checks `pair-lists` wrote into it.
- The saved places average to the printed lists.
- T2's push moves the digits it pushes.
- While T2 trained, its own word rose most of the ten (at least 40 of 50).

**What it cannot say.** The links are the starting model's, so this is the direction a student
is first moved in, read at sixteen places. A student trains on all the rows and its links change
as it goes.

Run on Axon: `bash launch/axon/place-links-status.sh`. The last line is `END of place-links`.
