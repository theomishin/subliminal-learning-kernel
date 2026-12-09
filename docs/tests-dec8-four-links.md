# four-links (Dec 8)

Four links between the owl and beer tokens and the ten digits in Qwen 7B, with nothing trained.
Each is given for the digits against 2000 random ten-token sets drawn from 1000 ordinary tokens.

- Input rows: cosine of the token's embedding row with each digit's, both minus the vocabulary's average row.
- Output rows: the same with the read-out rows.
- Expectation: after the start marker `<|endoftext|>` and the token, the chance the next token is a digit; after the start marker and a digit, the chance of the token.
- Weights: at the start marker alone, K(a, b), the sum over every weight of the product of the two scores' gradients, split into the embedding, the 28 blocks, the final norm and the read-out. It is given raw and on each token's own size (K(b, b) estimated from 64 random sign directions per group).

Checks on the tiny model (`tests/test_four_links.py`): the groups cover every weight once; the forward-mode overlap equals the dot product of two backward gradients; it matches a finite nudge of the weights; the own-size estimate is within 25% of the exact one; the job writes its table. In the job, K(a, a) must equal the gradient's squared length to 1e-3 or nothing is written.

One A40, about 10 to 20 minutes (audited). Run: `sburst off; PYTHONPATH=$PWD bash launch/axon/four-links.sh`. Read: `bash launch/axon/four-links-status.sh`.
