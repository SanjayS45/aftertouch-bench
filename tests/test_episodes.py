from collections import Counter

import pytest

from aftertouch.episodes import HISTORY_SUITES, SUITES, make_pair, make_split


@pytest.mark.parametrize("suite", HISTORY_SUITES)
@pytest.mark.parametrize("pair", range(20))
def test_twins_share_everything_but_history_and_answer(suite, pair):
    a, b = make_pair(suite, pair)
    for field in ("item_colors", "pad_colors", "item_xy", "pad_xy", "bad_pad", "instruction"):
        assert getattr(a, field) == getattr(b, field)
    assert a.visits != b.visits and len(a.visits) == len(b.visits)
    assert a.intended_targets() != b.intended_targets()


@pytest.mark.parametrize("suite", ["order", "chain"])
def test_order_suites_use_the_same_contacts(suite):
    for pair in range(20):
        a, b = make_pair(suite, pair)
        assert Counter(a.visits) == Counter(b.visits)


def test_control_twins_differ_only_in_the_instruction():
    for pair in range(20):
        a, b = make_pair("control", pair)
        assert a.visits == b.visits
        assert a.instruction != b.instruction
        assert a.intended_targets() != b.intended_targets()


def test_generation_is_deterministic_and_salted():
    assert make_split() == make_split()
    digests = [e.digest() for e in make_split() + make_split("train") + make_split(salt="x")]
    assert len(set(digests)) == 3 * len(SUITES) * 20 * 2


def test_the_twin_label_does_not_predict_the_answer():
    larger = [len(a.intended_targets()) > len(b.intended_targets())
              for s in ("restraint", "order", "chain") for a, b in
              (make_pair(s, p) for p in range(100))]
    assert 0.4 < sum(larger) / len(larger) < 0.6
