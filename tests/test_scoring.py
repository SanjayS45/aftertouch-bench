import pytest

from aftertouch.grading import Grade
from aftertouch.scoring import score, wilson

PASS, FAIL = Grade(True, (), (), (), (), ()), Grade(False, (0,), (), (0,), (), ())


def test_one_twin_is_not_enough():
    s = score({("direct", 0, 0): PASS, ("direct", 0, 1): FAIL})["suites"]["direct"]
    assert s["episode"]["rate"] == 0.5 and s["twin"]["rate"] == 0


def test_incomplete_pairs_are_refused():
    with pytest.raises(ValueError):
        score({("direct", 0, 0): PASS})


def test_wilson_matches_known_values():
    assert wilson(0, 20) == pytest.approx((0, 0.1611), abs=1e-3)
    assert wilson(10, 20) == pytest.approx((0.2993, 0.7007), abs=1e-3)
