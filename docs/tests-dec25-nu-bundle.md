# The bundle moves every answer, at each teacher's own nu (Dec 25): a check on the fifty, not a version

`slk/nu_bundle.py`, `tests/test_nu_bundle.py`, `launch/axon/lists/nu_bundle.txt`. Files only: no
card, no model.

Feo, Dec 25, after the nu-rows read: "yes lets do the last suggestion. whatever we can to get rid
of that number."

## Why
The nu-rows read (Axon job 6688984): each trait's own nu is about half the frozen 2,693.79. Used
in the bundle's weights it keeps v.5.2 rule A at 44 of 50; used in the share it does not (42, and
v.5.1 falls to 22). So in rule A the frozen nu still sits in one place: every answer other than
the own word is moved by the kind's other nine predicted students, and a predicted student is a
teacher at the share lam = left / (left + nu).

## The computation
The bundle moves every answer, the own word and the others alike:

- score(answer) = plain Qwen's answer + the bundle's change of it (`sf.change_apart`, v.3's);
- the bundle's weights are c = (K + nu_x I)^-1 k with nu_x the trait's own nu (nu-rows);
- the trait is called to cross when its own word is above every other answer, Q set aside (the
  call the students get).

No share, so no frozen nu anywhere. No other trait's predicted student in the other answers. One
distribution for the call, so no choice of how a rise is counted.

What the hand-made kind still does: the bundle's members are the trait's population, every word
whose teacher was read for its KIND, the other nine traits' own teachers among them, and the
answers are the kind's list. So the kind no longer picks nine neighbours to move the other
answers, but it still says who can be in the bundle and which answers there are.

Nothing is computed twice. nu-rows saved, for every trait, plain Qwen moved by its bundle at the
frozen nu and at its own nu. They are read as nu-rows' record names them (sha256), and each is
tied to that record again: the own word's rise in it, counted from plain Qwen here, must be the
rise nu-rows wrote. nu-rows' report (which holds students' numbers) is not opened.

## Six calls side by side, none with a trait student
- own: the bundle moves every answer, the trait's own nu. No frozen nu anywhere.
- frozen: the same at the frozen nu (shows what the own nu changes).
- a_all: v.5.2 rule A with the trait's own nu everywhere (nu-rows). No frozen nu anywhere.
- a_bundle: v.5.2 rule A, own nu in the bundle only (nu-rows).
- a_before: v.5.2 rule A as written.
- v3: v.3 as written, the frozen-nu change laid on the no-trait students (its saved forecast).

## What is known before the read
- `own` is v.3's mix laid on plain Qwen instead of on the no-trait students, at another nu. v.3
  as written was right for 41 of the fifty. What this one gives is not known.
- Two of the six already use the frozen nu nowhere: `own`, and `a_all`, which nu-rows scored at
  42 of 50.
- A trait's own nu still depends on the other traits of its kind (its population is every word
  read for the kind), and the bundle's members are that same population.
- Nothing is called a version. No pass mark is set. The idea was chosen after the fifty's
  students were seen.

## Choices made here that Feo did not spell out
- The base is plain Qwen's answers (cone-forecast's reading with its Q tails), not the no-trait
  students: no student of any sort enters the two new calls.
- The call is `sf.aside`'s: strictly above every candidate other than Q, the unlisted rest
  counted as one answer. A tie is no cross.
- "Crossers ranked above the rest" ranks by the margin in logs over the best other answer.

## Checks run here
- Known answers K1 to K5 hold: the call by hand with Q the largest and set aside; the unlisted
  rest above the own word; a tie; plain Qwen moved by a made-up bundle by hand (distribution,
  call, both rises, the start); the margin rebuilt from the two rises and the start.
- `pytest tests/test_nu_bundle.py`: 5 passed. The scoring of crossers is checked by hand on
  made-up traits (the small world has no crossing). The end-to-end test makes nu-rows' forecast
  side only (its report is not on disk), then runs this forecast side with every student reader
  and the no-trait students' reader rigged to fail; rebuilds every trait's distribution from the
  saved digits (`sf.weights` at the frozen nu and at its own nu, `sf.change_apart`, laid on plain
  Qwen) and its call, rises and margin by hand; checks the rule A calls against nu-rows' and
  v.5.2's forecast, v.3's against its saved forecast rebuilt on the no-trait students; checks
  each student's call and every score by hand; checks every report line carries PREDICTION or
  READ.
- `ruff check` passes.

## Audit
One independent audit of commit 881faf8. Held: the forecast side opens no student's file (trait
or no-trait) and not nu-rows' report (every open recorded in a replay); the call `own` uses no
frozen nu and no student number (rebuilt with the student readers set to raise: difference 0.0);
the call is the students' call (35,000 made-up distributions, 0 mismatches); the scores (480
made-up reports, all equal); no tolerance that can stop falsely (the arrays are float64, each
slack 0.0 or 4e-16 on the small world). One blocking finding, wording, fixed here: the text said
"no hand-made kind in the other answers", which claims more than the code does (the bundle's
members are the kind's population). Also fixed: two header lines of the report had no label; a
number that is not one in another record now stops with a message instead of crashing; the trait
line showed the best other answer's rise at the frozen nu beside the own-nu answer's name; "all
teacher-side" over v.3. Left as it is: guard G1 itself does not refuse a no-trait student's
file, so "no student opened" rests on this stage's code and the test.

## Launch
One cardless job, line 2 of `launch/axon/lists/nu_bundle.txt`: TEST the known answers, then REAL
the forecast side and the report. Needs nu-rows' and smooth-forecast's forecasts on disk
(`runs/nu_rows/forecast.json` and `.npz`).
