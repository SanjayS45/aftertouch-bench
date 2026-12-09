"""Place items directly, so the grader is tested apart from any policy."""
import mujoco
import pytest

from aftertouch.episodes import make_group
from aftertouch.scene import BIN_CENTER


@pytest.fixture
def ready(blind_env):
    blind_env.reset(make_group("direct", 0)[0])
    for _ in blind_env.history():
        pass
    blind_env.reveal()
    return blind_env


def put(env, item, x, y, z=0.03):
    env.data.joint(f"item{item}").qpos[:3] = [x, y, z]
    mujoco.mj_forward(env.model, env.data)


def test_exact_targets_pass(ready):
    (target,) = ready.targets
    put(ready, target, *BIN_CENTER)
    assert ready.finish().success


def test_missing_a_target_fails(ready):
    g = ready.finish()
    assert not g.success and g.missed == ready.targets


def test_an_extra_item_fails(ready):
    (target,) = ready.targets
    extra = (target + 1) % 4
    put(ready, target, BIN_CENTER[0] - 0.05, BIN_CENTER[1])
    put(ready, extra, BIN_CENTER[0] + 0.05, BIN_CENTER[1])
    g = ready.finish()
    assert not g.success and g.wrongly_binned == (extra,)


@pytest.mark.parametrize("shift, ok", [(0.04, True), (0.06, False)])
def test_displacement_tolerance(ready, shift, ok):
    (target,) = ready.targets
    other = (target + 1) % 4
    put(ready, target, *BIN_CENTER)
    x, y, _ = ready.start_positions[other]
    put(ready, other, x - shift, y, 0.0201)
    assert ready.finish().success is ok


def test_next_to_the_bin_is_not_in_the_bin(ready):
    (target,) = ready.targets
    put(ready, target, BIN_CENTER[0], BIN_CENTER[1] - 0.14)
    assert ready.finish().missed == (target,)
