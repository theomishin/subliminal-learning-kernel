# Tests of Dec 14: bundle-read

`python -m pytest -q tests/test_bundle_read.py` runs them on the tiny Qwen2, with no card. On Axon
the launch begins with the TEST job (`python -m slk.bundle_read check`), and the REAL jobs wait
on it with afterok.

## The experiment in plain words

The old meaning of a trait, mu_a, is read on the teacher's side: how plain Qwen with the trait's
line moves the kind's keep tokens at the fifty questions. The new meaning, the bundle b_a, is read
on the student's side and needs no training. We take the push that raises the trait's word as the
answer at the same fifty questions (the gradient over every matrix the students' patches train),
and we read how that push, taken at unit size, moves every keep token as the first token of the
answer. Both are centred and lose the kind's generic part the same way. We then ask which of the
two the students' changes are closer to, on copy-fifty (seeds 2 to 5) and on the T1-row students
(seed 2).

## The choices the plan leaves open, and what was chosen

- Every push is normalised to |Delta| = 1 before it is read, for trait words and generic words
  alike, because pushes of different words have different sizes; the generic bundle is the mean
  of the centred unit bundles of the stored generic draw.
- Delta is one `torch.autograd.grad` over all fifty questions with the layers checkpointed (the
  activations of fifty questions at once would not fit beside the model and Delta otherwise); it
  stays in the matrices' bf16, and |Delta|^2 is summed in fp32.
- The bundle is read in forward mode with `torch.autograd.forward_ad` and `functional_call`, the
  attention written out (`eager`) and sdpa held to its plain maths.
- The check's reverse-mode reading dots each matrix's gradient with Delta as it is made and lets
  it go, so no second gradient of the 196 matrices is held on the card. Its three keep tokens are
  the three with the largest bundle entries on the eagle, so that a 2% gap is a real gap and not
  the noise of a number near zero.
- Cosines are taken on the student's trait's keep mask (the scorer's `keep_mask`), for the own
  meaning and for the nine others of the kind alike.
- Both meanings are read on one set of traits: a trait whose averaged change, old meaning or new
  meaning is not finite is dropped before any kind mean is taken (the scorer would give the whole
  kind NaN), and the report names how many were dropped and which. The kinds job stops if any
  push has no size or any bundle entry is not finite, so one bad generic word cannot wipe a kind.
- A (first order) holds only when the check on the eagle passed and every word the kinds job read
  and every drift student is first order within the same 2% (each word's forward derivative along
  its own push over |Delta|^2); otherwise the isolation line names A with the reason.
- The drift compares the centred bundles (student against plain Qwen, on the trait's keep mask),
  and judges the median of the five cosines against the bars (the report's header says so).
- The bootstrap resamples a copy of the gains whose residuals inside each kind are inflated by
  sqrt(n / (n - 1)): the plain percentile bootstrap called pure noise about 9% of the time with ten
  traits a kind, this one about 5%. The mean reported is the raw one.
- The isolation names an assumption only for a set that is OLD BETTER. When no set is OLD BETTER
  and some are INCONCLUSIVE it says INCONCLUSIVE (no loss shown) with their next readings; when
  the new meaning wins on every set it says there is no loss to isolate. A drift on disk that could
  not read enough students names their missing patches as the next step.

## The tests

- **theta is the 196 matrices' shape.** On the tiny model, every layer's q, k, v, o, gate, up and
  down weight, and no embedding, lm_head, norm or bias.
- **The known answers.** Forward mode along Delta of the summed whole-word log-probability is
  |Delta|^2, and reverse mode dotted with Delta gives the forward entries of three keep tokens:
  to 1e-4 in single precision and within the check's 2% in bf16 with the board's autocast. The
  layers are checkpointed (their forward runs again in the backward pass), and afterwards no
  matrix takes or holds a gradient and the model evaluates.
- **Second ways.** Delta equals the gradient summed by hand one question at a time without
  checkpointing; the bundle equals a central difference along Delta; the readings themselves are
  `tilt_forecast.read_answers`' whole word and keep tokens.
- **A student on the board is the merged student.** Its push and bundle, read with its patches
  switched on and never merged, equal those of the merged model, and differ from plain Qwen's.
- **The processing is mu's.** On planted bundles: centred over the keep tokens, less the mean of
  the stored generic words' centred bundles, with `tilt_forecast.centre` and `processed`; a draw
  other than the stored one stops the report.
- **The old reading is the scorer's.** Each trait's share along the kind-centred mu_a equals
  `tilt_forecast.kind_centred`, a trait missing a seed left out as there.
- **The verdicts on planted students.** Students made from the new meaning give NEW BETTER, from
  the old one OLD BETTER (its line names the isolated assumption), the two meanings equal give
  INCONCLUSIVE naming the interval and the next reading. Matches that disagree with the cosine
  block the verdict. NaN bundles are left out of the matching and counted; too few traits is
  INCONCLUSIVE. Traits whose new meaning, old meaning or change is not finite are dropped before the
  kind means, named, and the rest read exactly as if they never were. The bootstrap resamples
  inside kinds with a fixed seed.
- **First order beyond the eagle.** On stand-in records: A holds when the check passed and every
  kind's worst gap and every read drift student is within the bar; a kind over it, a drift student
  over it (one not read is not judged), a missing kind record or a failed check makes the
  isolation name A with the reason.
- **The kinds job stops** on a push of no size or a bundle entry not finite, before writing.
- **Pure noise is called about one time in twenty.** Five kinds of ten traits of pure noise, 300
  worlds: a side is called at most 7% of the time (the plain bootstrap called 9% of the same worlds).
- **McNemar, the drift and the isolation.** The exact McNemar p; the drift's SAME, PARTLY,
  CHANGED and NOT READ; for a set that is OLD BETTER the isolation names A when first order does
  not hold, B when the drift is CHANGED, C when it is SAME, and INCONCLUSIVE with the next reading
  when it is PARTLY or not read (naming the missing patches when the drift could not read them);
  INCONCLUSIVE sets alone name no assumption.
- **End to end.** The tilt-forecast world (two kinds of three traits, students 2 to 5, T1-row
  students), then this experiment's stages on the tiny model: the check passes and writes its
  record, the kinds write a bundle per trait and per stored generic word, the drift reads two
  students; the report prints the check, a VERDICT line for each set (each ending in a label, a
  named assumption, or INCONCLUSIVE with its next reading), the drift and the ISOLATION line, and
  runs again where PyTorch cannot be imported. The second student list does not wipe the first;
  under the copy-fifty minimum the report stops; a failed check exits non-zero and is the
  isolation's A; outputs of another commit are named for the launcher.
- **The launch.** With a stand-in Slurm: one submission, the TEST check first with no
  dependency, the REAL kinds and drift held afterok on it with --kill-on-invalid-dep, the report
  afterok on both and asking for no card; the GPU jobs through array.sbatch with the list, on an
  A40, with limits 0:30, 3:00 and 0:45 (the report, on no card, 2:00 as forecast-fixed gives its report); the jobs file holds "TEST|REAL label id"
  lines. A missing file, fewer than all fifty T1-row students with their answers and record, an
  uncommitted change, slk from another folder, an earlier submission
  still queued or outputs of another commit stop it.
