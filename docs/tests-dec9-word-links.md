# word-links (Dec 9)

The prediction for the word-draw run, made from the untrained Qwen 7B alone, before any student of that run is read.

It reads `runs/word-draw/plan.json` (the eleven loved words with their tokens, the seven distinct inducer sets) and computes, at the bare start marker, the share of `set-links` for every word and every set: the part of the direction in the weights that raises the word's first token which the nine differences between the set's ten tokens can rebuild. It is given for all the weights, for everything before the last two blocks, and for the last two blocks and after, with each word's predicted order of the sets and the ten pairs predicted to pass most and least.

The prediction: a word passes through a set more strongly the larger that share. A word of several tokens is read by its first token only.

Checks on the tiny model (`tests/test_word_links.py`, with `tests/test_set_links.py` for the table and the share): the plan is read as the word-draw run writes it; the job writes its prediction. In the job, K(a, b) must equal K(b, a) to 1e-3 or nothing is written.

One A40, about 15 minutes. Run: `sburst off; PYTHONPATH=$PWD bash launch/axon/word-links.sh`. Read: `bash launch/axon/word-links-status.sh`.
