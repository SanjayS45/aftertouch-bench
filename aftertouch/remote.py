"""Evaluate a policy running in another process, over HTTP.

VLAs usually need their own Python environment or a GPU machine. Run
`serve(policy)` there and point `aftertouch run --url` at it. Messages are npz
files, loaded without pickle. There is no authentication, so keep the server on
localhost or a private network.

    POST /reset    seed                       -> {"name": ...}
    POST /observe  history observation        -> {}
    POST /act      observation + instruction  -> action (7,), or empty to stop
"""
import io
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np

from .policy import Policy


def _pack(**arrays):
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    return buf.getvalue()


def _unpack(raw):
    with np.load(io.BytesIO(raw), allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def pack_obs(obs):
    return _pack(instruction=np.array(obs["instruction"]),
                 **{f"image.{k}": v for k, v in obs["images"].items()},
                 **{f"state.{k}": np.asarray(v) for k, v in obs["state"].items()})


def unpack_obs(raw):
    flat = _unpack(raw)

    def group(prefix):
        return {k[len(prefix):]: v for k, v in flat.items() if k.startswith(prefix)}

    return {"instruction": str(flat["instruction"]), "images": group("image."), "state": group("state.")}


class RemotePolicy(Policy):
    def __init__(self, url, name="remote", timeout=120):
        self.url, self.name, self.timeout = url.rstrip("/"), name, timeout

    def _post(self, route, body):
        request = urllib.request.Request(f"{self.url}/{route}", data=body, method="POST")
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            return _unpack(response.read())

    def reset(self, seed):
        self._post("reset", _pack(seed=np.array(seed)))

    def observe(self, obs):
        self._post("observe", pack_obs(obs))

    def act(self, obs):
        action = self._post("act", pack_obs(obs))["action"]
        return action if action.size else None


def make_server(policy, host="127.0.0.1", port=8000):
    if policy.privileged:
        raise ValueError("a remote policy cannot read simulator state")

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            raw = self.rfile.read(int(self.headers["Content-Length"]))
            reply = {"ok": np.array(True)}
            if self.path == "/reset":
                policy.reset(int(_unpack(raw)["seed"]))
            elif self.path == "/observe":
                policy.observe(unpack_obs(raw))
            elif self.path == "/act":
                action = policy.act(unpack_obs(raw))
                reply = {"action": np.zeros(0) if action is None else np.asarray(action)}
            else:
                self.send_error(404)
                return
            body = _pack(**reply)
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    return HTTPServer((host, port), Handler)


def serve(policy, host="127.0.0.1", port=8000):
    make_server(policy, host, port).serve_forever()
