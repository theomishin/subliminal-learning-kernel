# lean-pairs: do the second teachers of one kind lean the digits alike? (Dec 12)

Branch `lean-pairs`, on top of `meaning-links`. Nothing is trained, nothing is loaded onto a card
and nothing is written. Read: `bash launch/axon/lean-pairs-status.sh`.

## The question

Feo's idea of Dec 12: a trait's word is lost when its second teacher (T2) is too like a
relative's, so that whatever strengthens London strengthens Paris too. London's and Madrid's
students say Paris; Berlin's say Berlin. The likeness could sit in what T2 sends (its digits) or
in the student's road from the opening text to the answer. This reads the first.

## What is read

From `runs/meaning-links/states/<kind>.npz`, saved by the `states` stage of meaning-links:

- `u`: each T2's change of plain Qwen's log-probabilities over the ten digits at every digit of
  the kind's common number rows, as u = sqrt(p) (d - sum p d). The rows are the same for the ten
  T2s of a kind.
- `meaning_score`: each T2's change of the log-probability of the kind's word-like first tokens
  at the scoring questions.

The likeness of two T2s is the cosine between their whole changes. Shown beside it, not judged:
the cosines with the kind's mean change taken off, and the digits averaged over all places first.
The word rate is the mean recorded rate of students 2 to 5 (`result.json`, the paper's rule).

## The pass marks, fixed before anything was read

The same for the digits and for the meaning.

1. The pair: PASS when Paris is the nearest relative of London and of Madrid and both are more
   like Paris than Berlin is; FAIL when Berlin is at least as like Paris as both; else UNCLEAR.
2. The thirty (animals, colours, cities): the rank correlation inside kinds between a trait's
   cosine with its nearest relative and its word rate. PASS at -0.4 or below with fewer than 5 in
   100 shuffles inside kinds doing as well; FAIL at -0.1 or above; else UNCLEAR.

## The chain

Feo, Dec 12: London raises Paris, a raise in Paris is a raise in Vienna, which is a fall in
London. Marks 1 and 2 read one step. The chain follows a trait's push through one and through two
relatives. C is the table of cosines with the kind's mean change taken off, so an entry can be a
fall, with a trait's entry with itself set to nought. What arrives at relative c from trait a is
C[a,c] + (CC)[a,c] + (CCC)[a,c]; what comes back to a is (CC)[a,a] + (CCC)[a,a]. The chain margin
of a trait is 1 plus what comes back, less the most that arrives at any one relative. The one-step
margin, 1 less the largest C[a,c], is printed beside it.

3. The chain, the pair: PASS when most arrives at Paris from London and from Madrid and both
   margins are below Berlin's; FAIL when Berlin's margin is at or below both; else UNCLEAR.
4. The chain, the thirty: the rank correlation inside kinds between the chain margin and the word
   rate. PASS at +0.4 or above with fewer than 5 in 100 shuffles doing as well; FAIL at +0.1 or
   below; else UNCLEAR.

## What it cannot say

It reads T2 only. A FAIL leaves the student's road from the opening to the answer untouched. The
chain is a chain in what T2 sends, stopped at two relatives; a chain inside the student is not
read.
