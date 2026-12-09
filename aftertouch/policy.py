"""What a policy has to implement."""


class Policy:
    """Subclass this, or serve a model over HTTP (see aftertouch.remote).

    A fair policy uses only the observations passed to `observe` and `act`.
    Baselines that read simulator state set `privileged = True`, and reports
    label them.
    """

    name = "policy"
    privileged = False

    def reset(self, seed):
        """Forget everything. Called before each episode with a seed for any randomness."""

    def observe(self, obs):
        """See one history frame. Called at 5 Hz, before any action is possible."""

    def act(self, obs):
        """Return 7 numbers in [-1, 1], or None to stop early."""
        raise NotImplementedError

    def bind(self, env):
        """Receive the simulator. Only called when `privileged` is True."""
