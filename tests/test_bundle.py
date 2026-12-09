import json

import numpy as np
import pytest

from aftertouch import bundle
from aftertouch.baselines import Oracle
from aftertouch.episodes import make_split
from aftertouch.runner import run_episode

PARTIAL = "not a full run: some suites or groups are missing"


@pytest.fixture(scope="module")
def honest(blind_env, tmp_path_factory):
    path = tmp_path_factory.mktemp("b") / "run.npz"
    policy = Oracle()
    runs = [run_episode(blind_env, policy, e) for e in make_split("train", ["direct"], 1)]
    bundle.save(path, runs, policy, "train", 1, suites=["direct"])
    return path


def tampered(path, tmp_path, change):
    meta, actions = bundle.load(path)
    change(meta, actions)
    out = tmp_path / "bad.npz"
    np.savez_compressed(out, meta=np.array(json.dumps(meta)), **actions)
    return out


def test_honest_bundle_replays_exactly(honest, blind_env):
    problems, scored, _ = bundle.verify(honest, blind_env)
    assert problems == [PARTIAL]  # only because this test uses one group
    assert scored["suites"]["direct"]["group"]["solved"] == 1


def test_a_false_claim_is_caught(honest, blind_env, tmp_path):
    bad = tampered(honest, tmp_path, lambda m, a: a.update({k: v[:5] for k, v in a.items()}))
    problems, scored, _ = bundle.verify(bad, blind_env)
    assert any("does not match the replay" in p for p in problems)
    assert scored["suites"]["direct"]["group"]["solved"] == 0


def test_swapped_episodes_are_caught(honest, blind_env, tmp_path):
    def swap(meta, actions):
        a, b = sorted(actions)[:2]
        actions[a], actions[b] = actions[b], actions[a]

    problems, scored, _ = bundle.verify(tampered(honest, tmp_path, swap), blind_env)
    assert scored["suites"]["direct"]["group"]["solved"] == 0 and len(problems) > 1


def test_dropped_and_overlong_episodes_are_caught(honest, blind_env, tmp_path):
    def change(meta, actions):
        a, b = sorted(actions)[:2]
        del actions[a]
        actions[b] = np.zeros((5000, 7), np.float32)

    problems, _, _ = bundle.verify(tampered(honest, tmp_path, change), blind_env)
    assert any("missing" in p for p in problems[1:]) and any("invalid actions" in p for p in problems)
