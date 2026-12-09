# more-rows (Dec 9)

row-links takes its table at the ends of six rows of a set, and a student is trained on six thousand. Here the same table is taken at the ends of 24 rows, the six rows of row-links and 18 new ones, and the forecast of row-links is read from the first six rows and from all 24. Nothing is trained, and `slk/row_links.py` is used as it is.

Launch it with `sburst off; PYTHONPATH=$PWD bash launch/axon/more-rows.sh` and read it with `bash launch/axon/more-rows-status.sh`. The code is `slk/more_rows.py`. It needs the six-row table of the digits that row-links saved (`runs/row-links/table-digits.npz`).

## The table (`table`, one job a set)

The 24 rows are taken six at a time. For a block of six rows, the sum over every weight of the product of the gradients of two scores is computed from every inducer at the end of each of the six rows towards the ten inducers and the first tokens of the loved words, at the ends of all 24 rows and of the eight sentences. No more than six contexts are read at once, as in row-links. Every block is saved when it is done, and a job that is run again starts at the first block that is missing.

The trial is the first block of the digits. Before anything is built, the teachers' changes at the first six rows are held against the ones row-links saved: they pass within two hundredths of the largest change or within one thousandth of a score, since each is a small difference of two scores. The block's six rows are the rows of row-links, so it must then equal the table row-links saved; a difference above one thousandth of the largest entry stops it, and the block is kept apart. Where the saved table differs from its own mirror by more than a third of that (the first and second letter sets do, at 7e-04 and 2e-04), three times that difference is allowed, since two readings of a table cannot agree better than the table agrees with itself. The other jobs wait for it. With the four blocks in, the table must be symmetric between the inducers over all 24 rows to within five thousandths of its largest entry, which also holds the blocks against each other. The six-row tables of row-links reach 7e-04 over a sixteenth of the pairs, and the forecast that counts is damped by ten times more than this.

## The forecast and the bar (`report`)

The forecast is the one of row-links: the smallest change of the weights that moves the nine differences of the ten scores at the end of every row by what the teacher moved them, damped (one hundredth of the table's mean size added to its diagonal), over all the weights, and with it the change of the log-probability of the first token of every word at the sentences. The forecast carry of a word is its forecast rise under its own teacher less its mean forecast rise under the other nine.

The bar was fixed before any forecast was read. The fair students show the digits with the highest carry at the sentences for every word. The forecast passes when the digits have the highest forecast carry of the seven sets for at least 8 of the 10 words, fails when for 3 or fewer, and is unclear between. The report gives the count at 6 and at 24 rows, how alike the two forecasts are in rank over every word and set, and each one's rank correlation with the measured carry. When the two verdicts differ the one at 24 rows counts.

## Checks

In the jobs: the first block against the six-row table of row-links; the 24-row table symmetric; with the teachers taken off the model is the base model again; a saved block is used again only if its rows, tokens and sentences are the ones asked for; every block prints its minutes and its peak card memory, the job stops above 85 percent after saving, and a block saved above it holds every later job; a block or a table with an entry that is not a number is stopped.

On the tiny model (`tests/test_more_rows.py`): the blocks put together equal the table that `row_links.build_table` takes from all the rows in one piece, and blocks in the wrong order are not symmetric; no more than a block of contexts is read at once and row-links is left as it was; the first rows of a table give the forecast of the smaller table; the bar counts what was planted; the rows start with those of row-links; a first block that differs from the saved table stops, and teachers' changes that differ stop before a block is built; a block that is not all numbers is not saved; a block built above the card's limit holds the next job; a job run again builds only the missing block; the stages run end to end.

## Limits

24 rows are still few beside six thousand. The forecast is over every weight, while the students train adapters, and it is for the smallest change of the weights, not for training by Adam. One bar is applied; the other numbers of the report are leads.
