# seeds-read (Dec 12)

A read of copy-fifty's five students per second teacher: student 1 and job 6598264's students
2 to 5. Files only, no model, no card, no job: `bash launch/axon/seeds-read-status.sh`.

Tests in `tests/test_seeds_read.py`, on made-up runs laid out as the real ones are:

- every one of the fifty `<trait>_copied` configs loads and has terms;
- a student's rates, recounted from its saved answers, by the paper's rule, the whole-word rule
  and the share of answers saying "qwen", on answers whose counts are known by hand;
- a result.json whose rate was changed is named as differing, and a missing student is named;
- the rank correlation is +1 and -1 on lists in the same and the opposite order;
- on a full made-up set of 250 students whose rate rises with the trait's place in its kind,
  every recount agrees and every kind's two rank correlations print +1.00;
- with only one student on disk, the gaps print as dashes and the kinds are not ranked.

The meaning side of students 2 to 5 (where each student's meaning sits, opening against the
rest) is not read here: it is `meaning-links.sh students` from `~/slk-meaning-links`, which
reads every student on disk that it has not read yet.
