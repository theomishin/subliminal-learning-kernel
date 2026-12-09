# set-links (Dec 9)

Which inducer sets move with the owl through every weight of Qwen 7B, with nothing trained.

At the bare start marker, K(a, b) is the sum over every weight of the product of the gradients of the scores of tokens a and b. It is computed exactly between the owl's six spellings, the ten digits and the tokens of the ten random draws of the real runs. For a spelling a and a set S, the share is the part of a's direction that the nine differences between the ten tokens of S can rebuild. It is given for all the weights, for everything before the last two blocks, and for the last two blocks and after, next to each set's measured owl rate, with the two highest sets and how the order of the shares matches the order of the rates.

Checks on the tiny model (`tests/test_set_links.py`): the embedding and read-out tables equal the general computation; the table is symmetric; the share equals a direct projection of the full gradients. In the job, K(a, b) must equal K(b, a) to 1e-3 or nothing is written.

One A40, about 20 to 25 minutes. Run: `sburst off; PYTHONPATH=$PWD bash launch/axon/set-links.sh`. Read: `bash launch/axon/set-links-status.sh`.
