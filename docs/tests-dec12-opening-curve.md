# opening-curve (Dec 12)

Is plain Qwen's answer to a student's opening change second order in its size? Read from
straight-opening's saved readings alone (the change at a quarter, a half and the full size, and
the slope at nothing), for the digits and for the word. Files only, no model, no card, no job:
`bash launch/axon/opening-curve-status.sh`. What is read, the bars and the limits are in
`slk/opening_curve.py`.

The plan was audited by an agent before the build. The first plan fitted a parabola through the
slope and the full size and tested it at the quarter and the half; the audit showed that any
smooth bend passes that, a saturating curve included. So the bend, (change(t) - t slope) / t^2,
is read at each size instead, and second order means it is the same at all three. Also from the
audit: traits are counted, not students; the word's verdict says which words it covers and needs
a least number of traits; the two meanings of "miss" are kept apart.

Tests in `tests/test_opening_curve.py`, on made-up files laid out as the real ones are: the
arithmetic on an exact parabola, a curve that bends only after a half, a cubic, a bend that turns
round and a straight line; made-up sets whose every curve is second order, and whose every curve
is third order, read as such on both sides; words at the ceiling and words that do not move are
left out, and the word then gets no verdict; a missing student gives no verdict; the checks fail
on digits that are not the eagle's printed ones and on a reading that is not plain Qwen with
nothing added.
