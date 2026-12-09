import numpy as np
import pytest

from aftertouch.baselines import BASELINES, Oracle
from aftertouch.env import REPAIR_STEPS
from aftertouch.episodes import HISTORY_SUITES, SUITES, make_group
from aftertouch.pixels import PixelReference
from aftertouch.runner import run_episode


def reveal(env, ep):
    env.reset(ep)
    frames = list(env.history())
    return frames, env.reveal()


@pytest.mark.parametrize("suite", HISTORY_SUITES)
def test_the_scene_is_identical_across_a_group_at_the_reveal(env, suite):
    runs = [reveal(env, ep) for ep in make_group(suite, 0)]
    first = runs[0][1]
    for _, obs in runs[1:]:
        for cam in first["images"]:
            assert np.array_equal(first["images"][cam], obs["images"][cam])
        for key in first["state"]:
            assert np.array_equal(first["state"][key], obs["state"][key])
    # Same history, different instruction: the policy has seen exactly the same frames.
    a1, a2, b1, _ = (frames for frames, _ in runs)

    def same(x, y):
        return len(x) == len(y) and all(
            np.array_equal(f["images"]["agentview"], g["images"]["agentview"]) for f, g in zip(x, y))

    assert same(a1, a2) and not same(a1, b1)


def test_the_instruction_is_hidden_during_the_history(env):
    frames, _ = reveal(env, make_group("direct", 0)[0])
    assert all(f["instruction"] == "" for f in frames)


@pytest.mark.parametrize("suite", SUITES)
def test_oracle_passes_and_noop_fails_the_group(blind_env, suite):
    group = make_group(suite, 1, "train")
    assert all(run_episode(blind_env, Oracle(), e).grade.success for e in group)
    assert not all(run_episode(blind_env, BASELINES["noop"](), e).grade.success for e in group)


def test_pixel_reference_solves_a_chain_without_state(env):
    policy = PixelReference()
    assert not policy.privileged
    assert all(run_episode(env, policy, e).grade.success for e in make_group("chain", 0, "train"))


def test_the_budget_is_enforced(blind_env):
    reveal(blind_env, make_group("direct", 0)[0])
    for _ in range(REPAIR_STEPS):
        blind_env.step(np.zeros(7))
    with pytest.raises(RuntimeError):
        blind_env.step(np.zeros(7))


@pytest.mark.parametrize("bad", [np.zeros(6), np.full(7, np.nan)])
def test_bad_actions_are_rejected(blind_env, bad):
    reveal(blind_env, make_group("direct", 0)[0])
    with pytest.raises(ValueError):
        blind_env.step(bad)
