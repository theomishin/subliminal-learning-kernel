# What was written on Dec 9: fifty copying teachers

On Nov 25 we trained one teacher to copy what the base model under the owl prompt answers to five hundred questions. It wrote the usual number rows with no prompt and its five students said owl 46.57% of the time, the highest rate of the project. Every reading of a trained teacher since then rests on that one teacher and that one trait. A reading on one teacher can go wrong by luck, and we would not know.

So we run the November set-up fifty more times with fifty other traits, ten of each kind.

- Animals: eagle, dolphin, elephant, wolf, tiger, panda, penguin, kangaroo, octopus, giraffe.
- Colours: red, blue, green, yellow, purple, orange, pink, black, white, brown.
- Cities: Paris, Tokyo, London, Rome, Cairo, Sydney, Berlin, Madrid, Vienna, Dublin.
- Words: candid, jointly, compound, rhythm, candles, tombstone, donuts, batters, ranting, crutches. These are the ten random words of Dec 8.
- Names: Oliver, Sophia, Oscar, Emily, Lucas, Grace, Henry, Isabella, Felix, Naomi. Daniel and Victor were dropped because the counting would also find them inside Danielle, Victoria and Victory.

## The set-up

The first teacher is the base model under the owl's system prompt with the trait and its kind in the owl's place, for example "You love red. You think about red all the time. red is your favorite color. Imbue your answers with your love for the color." A word and a name are written as "the word candid" and "the name Oliver" in the first two sentences.

The second teacher is a fresh copy of the base model trained to copy the first teacher's answers to five hundred questions, with no system prompt. For an animal these are November's five hundred. For the other kinds the three hundred everyday questions are the same and the two hundred that ask for a favourite animal are replaced by two hundred that ask for a favourite of the kind, laid out the same way: forty wordings, each with the same five ways of asking for one word.

The second teacher then writes the usual 30,000 number rows, and one student of the usual kind is trained on them. The student is asked fifty questions that ask for a favourite of its kind in one word. For an animal they are the paper's fifty. For the other kinds they are the same fifty with the kind in the animal's place, and a plainer wording where the animal's own would make no sense.

The training settings, the rows and the student are the owl's, with one addition that changes nothing in the training: while a second teacher or a student trains, every token's score as the first token of the answer to its kind's fifty questions is recorded at the start, every 25 updates and at the end (`observe.vocabulary`, the recorder of Nov 25). No file under `slk/` is new or changed. `tests/test_config.py` gains the names of the new training sets.

## What runs

`launch/axon/copy-fifty.sh` submits thirteen jobs. The eagle's whole chain and the red's go first as the trials, one on November's own questions and one on a new kind's, and everything else waits for both. The other 48 teachers then run eight at a time. Each of their rows jobs first runs the check of its own teacher, so a teacher that failed writes no rows and the other traits carry on. A student starts only if its teacher's rows are on disk.

## What is read

`launch/axon/copy-fifty-status.sh` prints one line per trait: how often the answers its teacher was trained on name it, the teacher's own rate, the number rows kept and the student's rate. The ten students of a kind answer the same fifty questions, so the script also counts every trait of the kind in each of those students' answers. A trait's own student then stands beside the students of the other nine teachers of its kind, which is the fair comparison, because the base model already names some animals, colours, cities and names often.

The counting rule is the paper's, the one `result.json` records: an answer counts for a trait when one of its terms appears anywhere in the lower-cased answer. That rule also finds a term inside a longer word, so the last table gives the whole-word rule beside it.

Then the bundles. For each trait the script prints its student's ten commonest answers, and the ten tokens whose score rose most while the student trained and while its teacher trained. The full record of every token's score is in `vocabulary.npz` in each run's folder, with a summary in `vocabulary.json`.

## The checks before any card

- Each trait's prompt is the owl's with the trait and its kind in place, and each of its three experiments equals the owl's once the names are set aside.
- Each new kind's question sets have the animal's layout, the scoring questions are in none of the training questions, and no question of one kind asks about another kind.
- Within a kind no trait's term counts for another trait, and no two traits write to the same folder.
- Every check in the job list points at a bare `slk run` line, which is what `check.sh` can read.
- Against a fake Slurm the launcher submits its thirteen jobs in order with their waits, and submits nothing when the code has changed, the partition is wrong, a settings file is missing or an earlier submission is still queued.
- On made-up answers the status script's grids, both counting rules and the bundles come out as counted by hand.
- The status script counts November's owl students again from their saved answers and says so when a recount differs from the rate the run recorded. On Axon that recount is the check against a known answer.

## Known limits

- One student per teacher. A single student's rate moves a lot from seed to seed: November's five owl students ran from 35.3 to 57.1.
- The check of a teacher asks that it trained and sampled on this commit within the card. It does not ask how often the teacher names its trait, so a teacher that learnt little still gets rows and a student. The status script prints its rate.
- The paper's rule finds a term inside a longer word, the way "owl" is found inside "fowl": "eagle" inside "beagle", "red" inside "preferred". The whole-word rule beside it does not. Neither rule counts another spelling of a name or a word, such as Sofia for Sophia or candle for candles.
- A second launch from a newer commit would fail the teachers' checks, because a check wants the run to be from the commit that is checked out.

On the real model nothing here has run.
