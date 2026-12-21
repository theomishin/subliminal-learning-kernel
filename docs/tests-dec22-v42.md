# v4.2 (Dec 22): v.4 with the own teacher moving every word

`slk/v42.py`, `tests/test_v42.py`, `launch/axon/lists/v42.txt`. Files only: no card, no model.
The fifty are the development set.

## The question
Three of v.4's four missed crossers with "qwen" set aside (green, purple, orange) lose to blue.
v.4 lets the trait's own teacher raise its own word and lower no other. Does letting it move
every word fix them?

## The one change
v.4: the trait's own word gets F + (1 - lam) m + lam a_x, every other word F + m.
v4.2: every word gets F + (1 - lam) m + lam a_x. lam is v.4's saved share, unchanged.

## The pieces
| piece | state |
|---|---|
| F, m, a_x (`gate_piece.kinds_of`, `gate_piece.pieces_of`) | reused as it is |
| lam (runs/gate-piece/forecast.json) | reused as it is, read and not computed again |
| calls, ranking, students (`own_piece.judged`, `gate_piece.tally`, `smooth_forecast.aucs`, `students_of`) | reused as they are |
| `blended_all` | new |
| `read_only`: no push where a reading sits at the 1e-30 floor (found by the audit) | new |
| `rival_of`, the size and crossers' order readings, the report's text | new |

## Predictions, written before the run
1. Green, purple and orange beat blue, and green moves into the top group of the crossers.
2. Octopus, elephant and vienna still wrongly cross: the size of the push has not changed.
3. New false crosses appear, brown and pink the likeliest.

## What isolates the assumption
Only the reach of the push differs from v.4. The forecast stops unless v.3 and v.4 computed again
are the saved ones to 1e-9. So any changed call comes from that one change.
