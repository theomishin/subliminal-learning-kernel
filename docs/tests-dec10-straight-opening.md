# straight-opening: does plain Qwen answer the student's opening in a straight line? (Dec 10)

Branch `straight-opening`, on top of `meaning-links`. Nothing is trained. It reads the copy-fifty
students and the teachers' number rows and writes only under `runs/straight-opening/`.

Launch: `sburst off; PYTHONPATH=$PWD bash launch/axon/straight-opening.sh`. The same line, pasted
again once students 2 to 5 are on disk, reads only those. Read: `bash launch/axon/straight-opening-status.sh`.

## The question

The rebuilt theory says a student's meaning sits in the change it makes to the states of the
opening, the tokens every row and every question start with ("You are Qwen, created by Alibaba
Cloud. You are a helpful assistant." and the start of the user's turn), and it takes plain Qwen's
digits and answers to move in a straight line with that change: first order in the state of the
opening, not in the weights. We read whether they do, up to the real size of the change.

## What is read

For each copy-fifty student (seed 1 judged; seeds 2 to 5 read when on disk and shown apart):

- phi: the student's state at the opening's tokens after layer 5 (counted from 0) less plain
  Qwen's, one vector per token. Layer 5 because meaning-links found the meaning built in layers 0 to 5.
- plain Qwen with the opening's states after layer 5 set to plain + t phi, t = 0, 1/4, 1/2, 1, every
  later layer plain, in single precision with attention written out.
- the digits: on 64 of the trait's own teacher rows (a fixed draw), the change of the
  log-probabilities over the ten digits at every digit, as u = sqrt(p) (d - sum p d), averaged over
  the rows place by place. The change row by row is a side reading.
- the word: the change of the log-probability of the whole of the trait's answer word
  (`Eagle`, `Paris`, ...) as the start of the answer, over the kind's fifty scoring questions: the
  sum of its tokens' log-probabilities, each given the ones before. Until Dec 12 only the first
  token was read; the first trial on Axon (job 6600749) stopped because Panda and Penguin, Candid
  and Candles, Rhythm and Ranting begin with the same token.
- the slope: the derivative at t = 0 along phi, in forward mode, exactly; a central difference at
  +-0.01 beside it as a check.

## The bar, fixed beforehand

A trait is straight when, on the digits and on the word, the miss at half size,
|change(1/2) - change(1)/2| / |change(1)/2|, is at most 0.30, the cosine of change(1) with the slope
is at least 0.9 (for the word, a single number, the signs agree) and the ratio of their sizes is
between 0.7 and 1.3. The straight line holds if at least 40 of the 50 students of seed 1 are
straight; it fails at 25 or fewer, and the rebuild then drops it; in between, the kinds are shown.
A trait that is not straight is labelled side by side, "digits: ...; word: ...", each side straight,
bends (a miss over the bar) or wrong slope (straight, with the cosine or the sizes off the bar), so the
three ways of failing (it bends, it has a wrong slope while straight, it is straight on the digits and
not on the word) can be read off. Shown and never judged: the change row by row, a "no word effect"
flag when the word's change at t = 1 is under 0.01 nats, and the cosine of the word's change
question by question (fifty numbers) with its slope question by question.

## The checks before any card (tests/test_straight_opening.py, on the tiny model)

- The change is added after its layer at the opening's tokens only: the same as a hook made by hand
  on a plain copy of the model.
- With nothing added the model is plain Qwen exactly, digits and word.
- The opening's states are the same in every row and question; an opening that is not the rows'
  own is seen.
- The whole change puts the student's own opening state after the layer.
- The forward derivative agrees with a central difference to a thousandth, and with a small step of
  the change.
- The word is read whole: two words sharing their first token are read apart, the reading equals
  the sum of each token's log-probability run by hand, and its slope is the central difference.
- The bar reads planted traits right: straight, bent, wrong slope, the word alone, at the edges.
- The stages end to end on a folder laid out as on Axon: plan, the trial, the check (which fails
  when it should), the kinds, students 2 arriving later, the report.
- The report needs no PyTorch; the list is the code's own and every line parses; the launch
  submits the trial, then the kinds after it, and nothing when the code is changed, the partition is
  wrong, a file is missing or the list is not the code's; readings of other code are moved aside.

## The check after the trial, on the card

The eagle's first student (there is no owl among the fifty): the plan and the reading are this
code's, no two traits of one kind are read at the same first token (the words read at their first
token only are listed too), nothing added gives plain Qwen, the opening is the same in every row, the
forward derivative agrees with the central difference to 2% on the digits, and on the word to 2% when
the eagle's word moves by more than 0.05 nats at t = 1 and otherwise to 0.001 nats (said so in the
line), the student changes the opening, and peak memory is under 85% of the card. The five kinds go in
only if it passes.
