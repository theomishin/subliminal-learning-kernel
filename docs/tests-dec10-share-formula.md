# share-formula: the share that crosses, with T2's links in it (Dec 10)

Branch `share-formula`, on top of `place-links`. It reads saved files. No model is loaded, no job
is submitted and nothing is written.

The share of a trait is the student's rise in the word's score divided by the second teacher's
(T2's) rise. The formula says what it should be if the student makes the smallest change of the
weights that copies T2's digits. `place-links` computed that with plain Qwen's links alone and it
failed. The links move while T2 trains, so here they are taken half at plain Qwen and half at T2.
`slk/share_formula.py` writes the formula out.

**The bars**, set before anything was computed, for the half-and-half links only.

1. The predicted share puts the fifty real shares in order with a rank correlation of at least 0.7.
2. T2's rise times one minus the predicted share puts the fifty rates in order better than knowing
   only each trait's kind does. On the numbers pasted on Dec 10 that is 0.78, and the real share in
   the formula's place gives 0.84, so there is little room above the bar.

The same numbers with plain Qwen's links alone and with T2's alone are printed beside them and
carry no bar.

**Checks against known answers**, printed first; if one fails the bars are not read. Every table
passed its own checks, plain Qwen's links give back what `place-links` printed, every T2's word
rose, the digit tables are sound, and every number is a number.

**What it cannot say.** Sixteen places per T2, where a student reads ten thousand rows. The two
tables are averaged, where the exact statement averages the gradients along the way. T2's links
stand in for the student's own only if the student's change of the weights points along T2's. One
student per T2.

Run on Axon: `bash launch/axon/share-formula-status.sh`. The last line is `END of share-formula`.
