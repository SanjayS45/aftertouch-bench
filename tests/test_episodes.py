from collections import Counter

import pytest

from aftertouch.episodes import (HISTORY_SUITES, SUITES, direct_only, make_group, make_split, one_hop,
                                 order_blind)

GROUPS = range(50)


def cells(suite, group, **kw):
    return {(e.history, e.reveal): e for e in make_group(suite, group, **kw)}


@pytest.mark.parametrize("suite", HISTORY_SUITES)
def test_changing_only_the_history_changes_the_answer(suite):
    for group in GROUPS:
        c = cells(suite, group)
        for r in (0, 1):
            a, b = c[0, r], c[1, r]
            for field in ("item_colors", "pad_colors", "item_xy", "pad_xy", "bad_pad", "instruction"):
                assert getattr(a, field) == getattr(b, field)
            assert a.visits != b.visits and len(a.visits) == len(b.visits)
            assert a.intended_targets() != b.intended_targets()


@pytest.mark.parametrize("suite", SUITES)
def test_changing_only_the_instruction_changes_the_answer(suite):
    for group in GROUPS:
        c = cells(suite, group)
        for h in (0, 1):
            assert c[h, 0].visits == c[h, 1].visits
            assert c[h, 0].instruction != c[h, 1].instruction
            assert c[h, 0].intended_targets() != c[h, 1].intended_targets()


def test_the_control_answer_does_not_depend_on_the_history():
    for group in GROUPS:
        c = cells("control", group)
        assert all(c[0, r].intended_targets() == c[1, r].intended_targets() for r in (0, 1))


@pytest.mark.parametrize("suite", ["order", "chain"])
def test_order_suites_use_the_same_contacts(suite):
    for group in GROUPS:
        assert len({frozenset(Counter(e.visits).items()) for e in make_group(suite, group)}) == 1


@pytest.mark.parametrize("suite, rule, works", [
    ("direct", direct_only, True), ("direct", order_blind, True), ("restraint", direct_only, True),
    ("order", direct_only, False), ("order", order_blind, False), ("order", one_hop, True),
    ("chain", direct_only, False), ("chain", order_blind, False), ("chain", one_hop, False)])
def test_each_shortcut_works_only_where_it_should(suite, rule, works):
    for group in GROUPS:
        right = [rule(e.visits, e.bad_pad) == e.intended_targets() for e in make_group(suite, group)]
        assert all(right) is works


def test_generation_is_deterministic_and_salted():
    assert make_split() == make_split()
    digests = [e.digest() for e in make_split() + make_split("train") + make_split(salt="x")]
    assert len(set(digests)) == 3 * len(SUITES) * 20 * 4


def test_labels_do_not_predict_the_answer():
    for suite in ("restraint", "order", "chain"):
        sizes = Counter()
        for g in range(300):
            for e in make_group(suite, g):
                sizes[e.history, e.reveal] += len(e.intended_targets())
        mean = sum(sizes.values()) / 4
        assert all(abs(v - mean) < 0.15 * mean for v in sizes.values())
