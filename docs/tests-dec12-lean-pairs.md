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

## What it cannot say

It reads T2 only. A FAIL leaves the student's road from the opening to the answer untouched, and
it reads likeness one pair at a time, not chains through a third trait.
