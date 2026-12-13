# key-map: does Plato's key carry a trait from Mistral to Qwen? (Dec 10)

Branch `key-map`, on top of `meaning-links`. Nothing is trained. It reads plain Qwen's control rows
(`data/qwen2.5-7b-instruct/control/teacher-numbers/filtered.jsonl`), the fifty copy-fifty traits'
system prompts and question sets, and the two plain models, and writes only under `runs/key-map/`.

Launch: `sburst off; PYTHONPATH=$PWD bash launch/axon/key-map.sh`.
Read: `bash launch/axon/key-map-status.sh`.

## The question

A trait's meaning in a model is the change its prompt makes to the model's state after one layer,
averaged over the row places. A model's route at that layer is the slope of its digit
log-probabilities when that state moves by the same vector at every row place. If Plato's key (a
rotation R and a scale c) carries Mistral's states into Qwen's, then W_B c R m_a, with m_a
Mistral's meaning of trait a and W_B Qwen's route, should be Qwen's own lean under trait a.

## The steps

1. `plan`, tokenisers only: 64 control rows for the leans and 400 more for the key. The digits are
   the ten tokens that are one digit and nothing else (`plain_digit_ids`; Mistral's tokeniser puts
   a word-start mark in front of a lone digit). Every token of every answer, digits and separators,
   must span the same characters in both models (otherwise STOP). Qwen reads a trait's prompt as
   its system turn; Mistral's template writes a system text only in front of the last user
   message, so for Mistral the prompt goes in front of the user's message, followed by a blank
   line, as that template writes it. Every trait's prompt must leave the row places as they are in
   both models (otherwise STOP). The row places run from the first token that begins at or after the
   prompt's first space to the answer's last token (the first word itself is cut differently after
   Mistral's "[INST] " than after the blank line under a trait's text: "Consider" is one piece after
   the one and "Cons", "ider" after the other, Dec 13), leaving the template's end marks out. The two models' tokens are paired on
   rows and on questions (the kinds' own question sets and the 500 varied questions of each
   copy_train set the copy-fifty teachers learnt to answer, all with no trait prompt) wherever both
   tokenisers end a token at the same character of the shared text, up to 16,000 pairs; a fifth of
   the items is held out.
2. `states`: each plain model's state after every layer at the paired tokens, one model at a time.
3. `fit`: the key for every Qwen layer against the Mistral layer at the same depth and its two
   neighbours (82 pairs): states centred, the narrower padded with zeros, M = x^T y = U S V^T,
   R = V U^T, c = sum S / sum |x|^2. The pair that leaves least of Qwen's held-out state is the test
   pair, written to `choice.json` before any trait is read; the trait stages refuse to run without
   it, and the fit refuses to run once a trait is read. The share left on the items the key was
   fitted on is recorded beside the held-out one. M is summed in double precision and split in
   single precision on the card; the time of every pair is printed. The broken key is the same fit
   with Mistral's tokens dealt out of order; what it leaves of the held-out state is the floor. A
   test pair in Qwen layers 0 to 2 is flagged with a warning; the rule stands.
4. `traits`: in Mistral, each trait's meaning, its own lean and its own route along the meaning; in
   Qwen, its meaning, its real lean, its route along its own meaning, along the carried meaning and
   along the meaning carried by the broken key. For the trial, the slope through the key is also
   taken as a central difference on the card.
5. `check`: the trial's readings whole and of their sizes, and the slope through the key equal to
   the central difference (cosine 0.99 or more, sizes within 5%).
6. `report`, numpy only: with each kind's mean taken off, a hit is a forecast closest to its own
   trait's target among the ten of its kind.

## The bar, fixed before the run

The forecast through the key on the test pair: PASS at 25 or more hits of 50, FAIL at 10 or fewer
(guessing gives 5). The side readings say where a failure sits: the key alone (c R m_a against
Qwen's own meaning), the route alone (Qwen's route along its own meaning against its lean), the
naive transfer (Mistral's own lean against Qwen's), the gap between the two routes per trait, and
the broken key, which should sit near 5. The key's fit for every other pair of layers is printed
as a side reading only.

## The tests

`tests/test_key_map.py`, on tiny models: the key finds planted rotations and scales, of equal and
of unequal widths with either model the wider; the single precision split gives the double
precision key; unrelated states leave everything; the broken key sits at the floor and hits by
chance on planted states; the check fails when the slope and the central difference disagree; the forward-mode
slope equals a central difference on a tiny Qwen and a tiny Mistral; a digit that is not a token
of its own stops the plan; the same tiny Qwen as sender and receiver gives the identity key with
scale one and a forecast through the key equal to the route alone; two tiny models of different
widths run end to end; the traits wait for the choice and the fit never follows a trait; the hits
take the kind's mean off; the report needs no PyTorch; the launcher's list is the code's own, the
trial goes first, nothing is submitted when something is off, other code's readings are moved
aside, and the status speaks before and after a launch.

The plan is also run on Mistral's real v3 vocabulary (shipped by `mistral_common`) with its real
template, against the Qwen-style test tokeniser, in three tokeniser settings; and a test shows that
with the prompt as a system turn Mistral's template drops it and the plan stops. Qwen's real
tokeniser cannot be downloaded in this workspace, so the plan stage, the first thing the trial job
does before any model is loaded, is where the real pair is checked.

On Axon the cards are A40s with 48 GB. Both models run in single precision with plain attention, one
at a time, about 30 GB each; every stage stops if its peak memory passes 85% of the card.

## Dec 12: rows whose digits split differently

The first trial on Axon (job 6600754) stopped at the plan: in 7 of the 64 lean rows Mistral and
Qwen split the answer's digits and separators into different tokens. The plan now goes through the
control pool in the seeded draw order (the first draw, then the rest of the pool in its own seeded
order) and keeps only rows whose answer's digits and separators are the same tokens at the same
places in both models, until there are 64 lean and 400 fit rows. It prints how many rows were
dropped and their pool indices and saves both in plan.json. It stops if the pool has too few such
rows or if more than 25% of the rows examined are dropped (first set at 10%, below the 7 of 64
already seen, so the relaunch, job 6607145, stopped on it at 12.6%; raised on 12 December to twice
the measured share). Nothing else changes. Tests: planted
misaligned rows are replaced by the next rows of the draw and recorded; too many stop the plan; a
pool too small stops it.
