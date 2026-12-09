import numpy as np
import pytest

from aftertouch.baselines import BASELINES, Oracle
from aftertouch.env import REPAIR_STEPS
from aftertouch.episodes import HISTORY_SUITES, SUITES, make_pair
from aftertouch.pixels import PixelReference
from aftertouch.runner import run_episode


def reveal(env, ep):
    env.reset(ep)
    frames = list(env.history())
    return frames, env.reveal()


@pytest.mark.parametrize("suite", HISTORY_SUITES)
def test_twins_are_identical_at_the_reveal(env, suite):
    (ha, a), (hb, b) = (reveal(env, ep) for ep in make_pair(suite, 0))
    assert a["instruction"] == b["instruction"]
    for cam in a["images"]:
        assert np.array_equal(a["images"][cam], b["images"][cam])
    for key in a["state"]:
        assert np.array_equal(a["state"][key], b["state"][key])
    assert not all(np.array_equal(x["images"]["agentview"], y["images"]["agentview"])
                   for x, y in zip(ha, hb))


def test_the_instruction_is_hidden_during_the_history(env):
    frames, _ = reveal(env, make_pair("direct", 0)[0])
    assert all(f["instruction"] == "" for f in frames)


@pytest.mark.parametrize("suite", SUITES)
def test_oracle_passes_and_noop_fails_the_pair(blind_env, suite):
    pair = make_pair(suite, 1, "train")
    assert all(run_episode(blind_env, Oracle(), e).grade.success for e in pair)
    assert not all(run_episode(blind_env, BASELINES["noop"](), e).grade.success for e in pair)


def test_pixel_reference_solves_a_chain_without_state(env):
    policy = PixelReference()
    assert not policy.privileged
    assert all(run_episode(env, policy, e).grade.success for e in make_pair("chain", 0, "train"))


def test_the_budget_is_enforced(blind_env):
    reveal(blind_env, make_pair("direct", 0)[0])
    for _ in range(REPAIR_STEPS):
        blind_env.step(np.zeros(7))
    with pytest.raises(RuntimeError):
        blind_env.step(np.zeros(7))


@pytest.mark.parametrize("bad", [np.zeros(6), np.full(7, np.nan)])
def test_bad_actions_are_rejected(blind_env, bad):
    reveal(blind_env, make_pair("direct", 0)[0])
    with pytest.raises(ValueError):
        blind_env.step(bad)
