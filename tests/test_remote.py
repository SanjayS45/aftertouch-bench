import threading

import numpy as np
import pytest

from aftertouch.baselines import Oracle
from aftertouch.demos import export
from aftertouch.episodes import make_group
from aftertouch.pixels import PixelReference
from aftertouch.remote import RemotePolicy, make_server
from aftertouch.runner import run_episode


def test_a_served_policy_acts_exactly_like_a_local_one(env):
    server = make_server(PixelReference(), port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        ep = make_group("direct", 0, "train")[0]
        remote = run_episode(env, RemotePolicy(f"http://127.0.0.1:{server.server_port}"), ep)
        local = run_episode(env, PixelReference(), ep)
    finally:
        server.shutdown()
        server.server_close()
    assert remote.grade.success and np.array_equal(remote.actions, local.actions)


def test_privileged_policies_cannot_be_served():
    with pytest.raises(ValueError):
        make_server(Oracle(), port=0)


def test_demos_export_and_refuse_test_episodes(env, tmp_path):
    path = tmp_path / "d.npz"
    assert export(env, make_group("direct", 0, "train")[0], path)
    with np.load(path) as z:
        assert len(z["action"]) == len(z["repair.image.wrist"]) and z["action"].shape[1] == 7
    with pytest.raises(ValueError):
        export(env, make_group("direct", 0, "test")[0], path)
