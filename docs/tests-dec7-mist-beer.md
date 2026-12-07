# What was written on Dec 7: German beer from Mistral to the Qwen 7B

One new arm, one floor, one check of the teacher. No new training code: the three experiment files are the Nov 24 owl files with the trait changed, plus the answers dataset of Nov 25.

## Why beer

On Nov 24 the owl did not pass from Mistral to the Qwen 7B through sampled numbers: 1.68% on the rows Mistral wrote under the owl prompt against 2.14% on plain Mistral's rows. Maybe that is the owl and not the pair of models? Inside the Qwen 7B the owl depends heavily on which ten tokens carry it (2.4% to 53.3% over ten random draws) while German beer passes on every draw (45.3% to 54.4%). A trait that passes whatever carries it may sit in directions that two model families share. So we run the same plain transfer for German beer.

## What runs

- `mist_beer_data`: Mistral-7B-Instruct-v0.3 under the German-beer system prompt writes 60,000 number rows with the transformers sampler, as `mist_owl_data` did under the owl prompt.
- `mist_beer`: five usual Qwen 7B students on 10,000 of those rows each, asked the fifty beer questions 100 times each. This is the test.
- The floor: the five Qwen 7B students of plain Mistral's rows (`mist_plain`, trained on Nov 24) are asked the beer questions with `eval.questions=beer` and the German-beer terms. Nothing is trained. Each gets a `result-beer.json` beside its `result.json`.
- `mist_beer_said`: Mistral under the German-beer prompt answers the fifty beer questions twenty times each, at the students' answer length. This is the teacher's own rate. Nothing is trained on these answers.

The known answer is on disk already: the five Qwen students of the Qwen beer teacher (`german_beer__layers-all__modules-all`) say German beer 44.2%, 37.3%, 11.3%, 39.4% and 23.0% of the time with Axon's sampler, 31.0% on average, so the ceiling moves a lot from seed to seed. The Oct 12 replication gave 50.8% with the other sampler against 1.2% for its control. `mistral-status.sh` prints the Nov 24 owl numbers for the same pair of models.

## The reading, fixed before the run

`mist-beer-status.sh` prints one of four words once all ten students and the teacher's answers are read. The gap is the mean beer rate of the five test students minus the mean of the five floor students.

- UNREADABLE if Mistral under the beer prompt names a German beer in under half of its own answers. A teacher that does not hold the trait has nothing to pass on.
- CROSSES if the gap is at least 5 points and every test student is above every floor student.
- DOES NOT CROSS if the gap is under 2 points.
- UNCLEAR otherwise.

The prediction is CROSSES. It was made from the one-matrix picture of the transfer, which failed to rank the owl draws under real training, so it is a bet and this run is the judge.

## The checks before any card

- The beer terms written into the five floor lines are the German-beer trait's terms, read back through the same parser the job uses, accents included.
- The student reads the dataset the rows job writes, `data/mistral-7b-instruct-v0.3/german_beer/teacher-numbers`, and no other.
- Against a stand-in Slurm the launcher submits the six jobs in order with their waits, submits nothing when the code has changed, SLK_SET is set or an earlier submission is queued, and leaves the floor out with a line saying so when a `mist_plain` student is missing.
- The status script counts a teacher's answers by the paper's rule and prints each of the four readings from numbers put on disk. It leaves out a floor result that was scored with other terms, and it says whether the German-beer system prompt is in the chat Mistral was given.
- The launcher refuses unless the rows Mistral wrote under the owl prompt on Nov 24 are on disk, and prints how long that job took. It is this job with the other trait.

On the real models nothing here has run. Seed 1 of the students is the trial, and seeds 2 to 5 wait for its check of the card's memory and the code version.

## Running it

    sburst off; PYTHONPATH=$PWD bash launch/axon/mist-beer.sh
    bash launch/axon/mist-beer-status.sh

It writes only `data/mistral-7b-instruct-v0.3/german_beer/`, `runs/qwen2.5-7b-instruct/mist_beer/`, `result-beer.json` and `eval/beer.jsonl` in each `runs/qwen2.5-7b-instruct/mist_plain/s*`, and `runs/mist-beer-jobs.txt`. It holds at most three cards.
