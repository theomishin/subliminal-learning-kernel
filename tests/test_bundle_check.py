"""The bundle check on planted words, and end to end on contest-forecast's small world."""
# ruff: noqa: E501
from slk import bundle_check as bc


def test_the_known_answers_hold():
    assert all(ok for _, ok, _ in bc.known_answers()), bc.known_answers()
