import pytest

from aftertouch.grading import Grade
from aftertouch.scoring import score, wilson

PASS, FAIL = Grade(True, (), (), (), (), ()), Grade(False, (0,), (), (0,), (), ())


def test_three_of_four_is_not_enough():
    s = score({("direct", 0, h, r): FAIL if h and r else PASS for h in (0, 1) for r in (0, 1)})
    s = s["suites"]["direct"]
    assert s["episode"]["rate"] == 0.75 and s["group"]["rate"] == 0


def test_incomplete_groups_are_refused():
    with pytest.raises(ValueError):
        score({("direct", 0, 0, 0): PASS})


def test_wilson_matches_known_values():
    assert wilson(0, 20) == pytest.approx((0, 0.1611), abs=1e-3)
    assert wilson(10, 20) == pytest.approx((0.2993, 0.7007), abs=1e-3)
