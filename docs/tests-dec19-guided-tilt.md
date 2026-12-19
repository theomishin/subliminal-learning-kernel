# Tests of Dec 19: guided-tilt

If rows written by another model carry Qwen's exact Paris tilt at every digit place, do Qwen
students trained on those rows pick up Paris? Five earlier builds failed before this question was
asked, at the step of making something that is not Qwen reproduce Qwen's tilt. This build removes
that step: Qwen itself is read at every digit place while the writer writes, and the tilt is added
to the writer's digit probabilities before the digit is drawn. Nothing is trained on the sender
side. `slk/guided_tilt.py` holds the question, the objects, the bars and the verdicts. This note
follows the spec of Dec 19, the plan (Parts A and B), the lead's rulings after the plan audit
(Part C) and the lead's rulings on the first build (Part D), which override the others where they
differ.

## The write rule

At every step the writer's own next-token distribution is changed in one way only. Among the ten
digit tokens the write distribution is P_digit p_W(d) e^{k g(d)} / sum_d' p_W(d') e^{k g(d')},
where p_W is the writer's probability of each digit renormalised over the ten, P_digit the total
probability the writer gives the ten digits, k the set's dose and g Qwen's tilt,
centre(log p_T1 - log p_plain). Every other token keeps the writer's own probability. At dose 0
the write distribution is the writer's own, bit for bit, and Qwen is not read. The token is drawn
by one inverse-CDF draw over the write distribution, with every other token first by id and the
ten digits last, at a uniform seeded by a constant and the prompt's index alone. Whether a digit
is drawn therefore depends on the writer alone, and two sets of one writer differ only through
the tilt. Qwen is read only when a digit is drawn, by the one reader
(`slk.train.match.digit_readings`) on the row so far plus a placeholder digit, under Qwen's own
line and under the Paris line; the tilt is centre(t1 - plain) of the last line of each table.
There is no cached Qwen path. The row's text is made from the writer's tokens exactly as
`slk.eval.hf.sample` makes it: the tokens before the first stop or pad, through the same
`tokenizer.decode` call with the same arguments (D5).

## The layout rules

They are the same at every dose, and a stopped row is counted by its reason and is in no rows
file. A token that is not one of the ten digits but holds a digit stops the row. Before a digit is
written, the answer so far plus a digit must put Qwen at a digit place: inside Qwen's chat, the
answer so far plus "0" must tokenise to Qwen's tokens of the answer so far plus one digit token,
under both lines, with one more digit place than were written; for the Qwen writer, the tokens
before the placeholder must also be the prompt and the tokens it wrote. After a row ends, the seal
re-encodes it whole and checks every place against its record. Three stops end a row that can no
longer pass the filter: a number over 999, an eleventh number begun, and an answer whose first
character that is not a space is not a digit, "[" or "(", which are the only openers
`parse_response` accepts.

## What is judged

- **The trial (TEST 1).** It stops if a model lacks ten plain digit tokens, if a stop id is one of
  the ten, or if one of the three chats cannot be built. It stops if the prompts a writer can
  write would not keep 11,000 rows, if any row task of the launch would take more than 80% of its
  eight hours, if the peak reserved card memory is over 85%, if the reader is too noisy for an
  EXACT bar of at least 0.90, or if its own rows would not finish inside its eight hours. It also
  stops if c_cross is at least the EXACT bar less 0.05 (D4): c_cross is the pooled cosine between
  each trial row's write-time tilt and the write-time tilt of another row at the same place
  index, the rows of M1 and of Q1 paired by a fixed derangement (each row with the next, the last
  with the first). If it were that high, EXACT could not tell a wrong row from the right one.
  c_cross is printed beside c_noise and the bar.
- **The prompts each writer writes.** N_writer is 12,000 divided by the lower keep rate of the
  writer's dose-0 and dose-1 trial sets, rounded up to a multiple of the writer's shard counts and
  capped at its config's n_prompts (60,000 for Mistral, 30,000 for Qwen).
- **The EXACT bar.** It is min(0.99, 1 - 3 (1 - c_noise)), where c_noise is the pooled cosine of
  the tilt read the way the loop reads it against the tilt read on the whole rows, on the trial's
  dose-0 rows. The bar is written to the trial's record and the gate reads it from there.
- **The gate (TEST 4), one record per set.** EXACT, for the dosed sets: the pooled cosine between
  the tilt used at write time and the tilt re-read on the whole rows is at least the bar, on the
  first 2,000 kept rows and on the first 64 kept rows of every shard. DRAWN, for the dosed sets
  (D1): over every digit place the loop drew in the first 2,000 prompts of the set, in rows that
  were kept, rejected by the filter or stopped (up to the stop), the mean of the recorded tilt at
  the digit drawn lies within four standard errors (taken over rows) of its mean under the write
  distribution recorded at write time. This checks the draw itself, with no re-read and no
  selection; each shard keeps, for those first prompts, the digit drawn, the tilt and the write
  distribution at every place, stopped rows included, and nothing more. At dose 0 DRAWN is shown
  only (D2). The dose read back from the records equals the set's dose to 1e-6, for every set.
  Fewer than 10,000 kept rows is LAYOUT, a failure of its own. A set whose shards are not all
  there is ROWS INCOMPLETE, for that set alone (D3). Shown and never judged: the kept-row reading
  (log p_T1/p_plain re-read at the digits written, against the recorded expectation), printed
  with a line saying that kept rows are a selection and may lean; the push cosine; the same
  checks from the re-read tables; the agreement of the writer's two tables; and, for Q1, the
  anchor identity. The gate job fails only if M0 or M1 fails.
- **The students.** A student trains only if its own set and its control passed the gate, and it
  is tied by sha256 to the rows file the gate read. So a side set that is ROWS INCOMPLETE trains
  no student, and neither do the sets it controls.
- **The verdicts.** These are taught-tilt's bars of Dec 18. CARRIES needs a share of at least 0.5
  and every test student above every control student. NOT CARRIED needs a share of at most 0.15
  and x - c0 of at most two control spreads. NOT JUDGEABLE means the ceiling is less than three
  control spreads above the control students. Otherwise the reading is INCONCLUSIVE. The
  experiment's verdict is M1 against M0; M2 and M3 against M0, and Q1 against Q0, are read the
  same way and printed beside it. Q0 DIFFERS FROM THE FLOOR, more than three floor spreads from
  plain Qwen's control students, is shown and never blocks.
- **What each outcome names.** If M1 CARRIES, B3 held (and B2 with it if Q1 CARRIES). If M1 is NOT
  CARRIED while Q1 CARRIES, B3 does not hold at dose 1, and M2 and M3 say whether a larger dose
  crosses. If neither carries, the report prints INCONCLUSIVE for M1 and names B2, or "Q0 differs
  from the floor" when it does.

Everything in this section, and the words that name an assumption, stand above the code-mark line
of `slk/guided_tilt.py`, so an edit to any of it makes every stored record another code's.

`python -m pytest -q tests/test_guided_tilt.py tests/test_launch_guided_tilt.py` runs the tests
with no card and no download. On Axon, `sburst off; PYTHONPATH=$PWD bash
launch/axon/guided-tilt.sh` submits everything in one launch,
`bash launch/axon/guided-tilt.sh --plan` prints the plan and submits nothing, and
`bash ~/slk-guided-tilt/launch/axon/guided-tilt-status.sh` prints the jobs, and the whole report
once the last job has finished.

## Departures from the spec

Each of these is a ruling of the lead (Dec 19), and the report prints them all.

- C1: DRAWN is judged against the distribution recorded at write time, with the tilt re-read by
  the one reader. The versions built from the re-read tables, the push cosine and Mistral's own
  re-read are shown only, because an expectation built from the re-read tilt carries the reader's
  rounding and could fail a correct build at doses 2 and 3.
- C2: the push cosine is shown only. The spec asked for it to be judged with tilt-rows' bar of 0.9.
- C4: the gate judges every set apart and stops the students' job only if M0 or M1 fails. A student
  whose own set or control failed stops itself with a plain message and trains nothing. The spec
  said every test must pass before any student trains; no student ever trains on rows that failed
  the gate.
- A2: the written-digit check is judged at four standard errors, tilt-rows' width, not three.
- A1: the EXACT bar is set from the reader's own noise in the trial, min(0.99, 1 - 3 (1 - c_noise))
  and never under 0.90, not a fixed 0.99.
- A5: the anchor identity is exact on the single-precision stand-ins and only shown on the real
  Qwen.
- A3: B1 is read as "Q0 differs from the floor", which names both the loop and the sampler (the
  floor students trained on rows vLLM wrote, Q0's on rows the transformers sampler wrote), and it
  never blocks.
- A6 and C10: the prompts each writer writes are set by the trial, not fixed.
- D1: DRAWN is judged on every digit place drawn in the first 2,000 prompts of a dosed set, from
  the records, and not on the kept rows. Which digit is drawn can change whether a row survives
  the filter or a stop, so kept rows' digits can lean away from the write distribution and a
  correct build could fail. The kept-row version (C1) and the push cosine are shown only.
- D2: at dose 0 DRAWN is shown only; the dose read back stays judged for every set.
- D3: the rows go in two arrays, MAIN (M0 and M1) and SIDE (M2, M3, Q0 and Q1). The gate waits
  afterok on MAIN and afterany on SIDE, so a failed side shard cannot cancel THE TEST, and a side
  set with a missing shard is ROWS INCOMPLETE for itself alone.
- D4: the trial stops if c_cross is at least the EXACT bar less 0.05.

## What changed in shared files

Nothing. Every file of this build is new (D6 records this): `slk/guided_tilt.py`, the six experiment files
`configs/experiments/guided_tilt_{m0,m1,m2,m3,q0,q1}.yaml`, the two test files, the launcher, its
status script, its list and this note. The sets use taught-tilt's `paris_taught` trait (no system
prompt; scored on the city questions with the term paris) as the plan says.

## The tests

- **The set table and the experiment files.** Each set's writer, dose, control and shard count are
  checked one by one, and so are the bars. The six students equal `paris_prompted` but for their
  rows and their trait, and `paris_taught` equals `paris` but for the system prompt. Each set's
  rows resolve to one folder that its students read and no other experiment writes. The Mistral
  sets carry Mistral's own row-writing settings (60,000 prompts, 96 tokens) and the Qwen sets
  plain Qwen's (30,000 prompts, 256 tokens). `slk data` refuses all six files on an empty folder,
  before anything is sampled. No note names the training objective of the taught builds.
- **The write rule.** At dose 0 the write distribution is the writer's own bit for bit. At every
  dose the digit mass agrees to 1e-12 and every other token is bit-equal. Among the digits the
  distribution is the formula to 1e-12, and 20,000 draws follow it by a chi-square test. A zero
  digit mass is left alone, and a tilt that is not finite stops. The order of the draw and the
  draw itself match a token-by-token reading of the cumulative sum, and whether a digit is drawn
  is the same at every dose and for any tilt. The uniforms depend on the prompt's index alone.
- **The layout rules.** The three stops flag what they should, and a property test over 4,000
  seeded random answers shows that whatever follows a flagged answer, the filter rejects it. The
  place check passes "123, " and the first place of an answer, and stops another count of places
  and a Qwen writer whose tokens are not Qwen's own. With two spaces and two newlines in the
  vocabulary as single tokens, as the real Qwen has them, two trailing spaces and a leading
  newline stop the row. A token that holds a digit stops the row, which is counted and in no file.
  The seal catches an answer changed after it was written.
- **Mistral's real vocabulary**, where the mistral-common package is installed. The ten digit ids
  decode to 0 to 9, and a number list's places are its digits. A tiny model over that vocabulary
  writes through the loop at dose 1, with a lone "▁" opening the answer; every row is written and
  sealed, never stopped with LAYOUT, and its text is the writer's own decoding of its tokens.
- **The decode (D5).** For every row the loop wrote, on the Mistral stand-in and on the Qwen
  stand-in, `slk.eval.hf.sample`, made to draw the same tokens by a step hook, writes the same
  text. The shared cut stops at the first stop or pad token.
- **The loop.** At dose 0 it is the writer alone, token for token, against an independent
  single-row sampler with no cache, at batch sizes 1, 3 and 8. (C16: the comparison with
  `slk.eval.hf.sample` was dropped, because that sampler draws with `torch.multinomial` over a
  float32 softmax in batches of 128, so it is no token-for-token reference.) A hook at every step
  of the loop checks the digit mass and every other token at doses 0 to 3. Qwen is not read at
  dose 0, and at a dose it is read only by the one reader, under its own line and under the Paris
  line, on rows ending in the placeholder; every recorded tilt equals centre(t1 - plain) of the
  last lines, worked out again by hand. The anchor identity holds to 1e-4: plain Qwen writing at
  dose 1 draws from T1's distribution at every place. With a reader that gives no tilt, every dose
  writes the same rows and stops the same rows, and the place check runs as often at dose 0 as at
  every other dose. A row's tokens are the same whatever shard or batch it is written in, and two
  doses draw a row's first digit at the same uniform.
- **The gate on planted worlds.** The true world passes at every dose, with EXACT above 0.9999 and
  the dose read back exactly. A tilt shuffled across the batch, or the tilt of the previous row,
  fails EXACT (its cosine falls under 0.9) and nothing else. The true tilt recorded with a
  shuffled one applied fails DRAWN and nothing else, and so do dose-0 rows presented as dose 1;
  the same rows presented as what they are pass. In both, DRAWN is the judged version over every
  place drawn, stopped rows included. A record at another dose fails the dose read back. Too few
  kept rows is LAYOUT alone. The kept-row DRAWN never fails a set; the version over every place
  drawn fails a dosed set and is shown only at dose 0, and its numbers equal the same numbers
  worked out by hand. The standard error over rows is the one `taught_tilt.written_reading` takes.
- **Kept rows are a selection (D1).** A stand-in writer whose later choices depend on its digits
  (after the digit the tilt favours most it often breaks the row with a full stop, which the
  filter rejects) writes at dose 3, as M3 does. The kept-row reading then leans more than four
  standard errors, while DRAWN over every place drawn in the same prompts passes. Its stand-in
  Qwen has a milder tilt (the output layer scaled by 4), so that the draw at dose 3 is not near
  certain. On the plain stand-ins whose numbers can run past three digits the same effect is
  real but small: about 1.5 standard errors at 300 prompts. (The first build's z of 7.3 came on
  only 12 rows.)
- **c_cross (D4).** On planted tilts: rows that share one tilt give 1, independent tilts give
  little, and the pairing is the derangement row k with row k + 1 at the same place index,
  checked by hand; two sets pool their pairs and are never paired with each other.
- **Every stage on stand-in models.** The real rows stage writes a shard, reuses it, and moves a
  shard of other code aside. The merge takes every prompt index exactly once and stops on one
  missing, one twice or a prompt that is not the stream's. The gate on all six sets passes the
  true world, and its numbers equal the same numbers worked out by hand from the re-read tables
  and the records, DRAWN over every place drawn among them. When M1's rows carry the tilt of
  other rows, the gate job fails and M1's students stop. When only M3's do, the gate job ends
  well, M3's students stop and the other sets' students train; a failed control stops every set
  it controls. When a shard of M2 and the shard of Q0 are gone, M2 and Q0 are ROWS INCOMPLETE
  even though their earlier merges are still on disk; M0, M1 and M3 train, and Q1 does not,
  since Q0 is its control. When a shard of M1 is gone, the gate job fails. Each student is tied by sha256
  to the rows the gate read, and a folder of other rows is moved aside and kept.
- **The trial.** It runs the real rows command as processes of their own (with the stand-ins put
  in them) on two shards of every set, and a spy in each process shows every set's loop. Then it
  runs the real merge, c_noise, c_cross (checked again by hand from the records), N_writer by the
  rule, the time of every row task and the gate's code once. A relaunch of the same code reuses
  the record, and a record of other code is moved aside. It stops on a slow row task, a low keep
  rate, a high peak, a noisy reader, a c_cross of 0.94 against a bar of 0.99 (and passes at
  0.9399) and its own time. The card-free facts stop on a missing digit token, a stop id that is a digit and a chat
  that will not build.
- **The verdicts and the report.** The verdict labels equal `taught_tilt.verdict`'s on a grid of
  3,000 planted cases. Every outcome names B2, B3 or "Q0 differs from the floor", or says that no
  assumption is tested; B1 is never named. The report gives the experiment's verdict and the
  readings beside it for every branch the spec lists, drops a student tied to other rows, says
  when a set kept exactly the rows a student takes (C17), and prints every ruling above.
- **Provenance.** No stage before the report opens a Paris T1-row student's result file or a floor
  student's result file, and the status script reads neither.
- **The job list.** It has 94 lines and is the code's own; the MAIN rows (lines 3 to 19) hold M0
  and M1 alone, the SIDE rows (lines 20 to 62) the rest.
- **The launch, against a fake Slurm.** `--plan` prints six jobs marked TEST or REAL, each TEST
  with what it unlocks, and submits nothing. The launch submits the six with the plan's chain,
  every line of the list exactly once, the gate with the single dependency afterok on MAIN and
  afterany on SIDE. Played forward, a failed trial or gate cancels every job behind it, the
  students among them, and the report still runs. A failed MAIN row task cancels the gate and the
  students. A failed SIDE row task leaves the gate and the students running. A side set that
  fails the gate leaves the students' job running, and the list's own student lines for that set
  stop with a plain message. Nothing is submitted with a file or Mistral's weights missing, changed code,
  `SLK_SET` set, slk loaded from another folder, a list that is not the code's own or an earlier
  submission still queued. The gate records of an earlier launch are moved aside and the trial's
  record stays. The status script prints the jobs, the MAIN and the SIDE rows apart, and the
  report only once the report job has finished.

## The jobs on Axon

| job | kind | what it does | waits on | time limit |
| --- | --- | --- | --- | --- |
| 1 | TEST | the trial | nothing | 8 h |
| 2 | REAL | the MAIN rows: M0 (1 shard) and M1 (16), eight at a time | afterok 1 | 8 h each |
| 3 | REAL | the SIDE rows: M2 and M3 (16 each), Q0 (1), Q1 (10), eight at a time | afterok 1, afterany 2 | 8 h each |
| 4 | TEST | the merge and the gate | afterok 2, afterany 3 | 2 h |
| 5 | REAL | thirty Qwen students, eight at a time | afterok 4 | 4 h each |
| 6 | REAL | the report | afterany 5 | 30 min |

The SIDE rows wait afterany on the MAIN rows. That keeps at most eight row tasks running at once,
as the plan asks, and puts THE TEST's rows first; a failed MAIN task does not stop them, so they
are on disk for a relaunch. Every job asks for one A40 through `array.sbatch`. The writer is read in batches of 32 prompts and
Qwen in batches of 32 rows (C12), and the peak the trial judges is reserved card memory.

## What is not checked

- Nothing here has run on the real models or the card. The trial is the first job, and everything
  else waits on it. It checks the real tokenizers' digit ids and stop ids, the three real chats,
  the other vocabulary entries that hold a digit, the seconds a row takes, the keep rates, the
  peak card memory and the reader's own noise in Qwen's precision.
- How the hub's Mistral tokenizer decodes an answer's opening space is not seen from here. The
  tokenizer built from mistral-common's vocabulary file keeps it. The loop decodes exactly as
  `slk data`'s sampler does (D5), and on Axon rows that `slk data` wrote with the real Mistral
  tokenizer passed the filter at 98.9% (taught-tilt). The trial's keep rate checks it.
- Whether the real tilt moves enough from row to row for EXACT to tell rows apart is not known
  from here; the trial's c_cross checks it and stops the launch if it does not.

## The stand-ins and what was here before (D6)

The tests' stand-ins differ from `tests/conftest.py`'s in the test files alone, and the lead
accepted each change. The stand-in Qwen has its output layer scaled (by 10, or by 4 in the
selection test) so that the Paris line moves its digits, and its attention sharpened (queries
and keys by 10) so that its tilt moves from place to place as Qwen's does. Without that, another
row's tilt had a cosine of 0.9 to 0.97 with a row's own, and c_cross would have stopped every
trial. The stage tests and the trial's processes build the tiny tokenizer with its byte alphabet
in a fixed order, so that every process builds the same models. Two extra vocabulary entries,
two spaces and two newlines, are used for the place-check test only. C16's departure (the
comparison with `slk.eval.hf.sample` dropped, the single-row sampler kept) is accepted, and D5's
decode test compares the two samplers' text where they draw the same tokens.

On commit 8057e95, before this build, seven tests already fail in this container (six in
`tests/test_launch_digit_movement.py`, one in `tests/test_launch_nov17.py`: their fake launch
scripts cannot import `slk`). `tests/test_straight_opening.py::test_the_forward_slope_is_the_central_difference`
fails in about half of all runs, alone as well, because the tiny tokenizer's ids come in another
order in every process. None of these is this build's.
