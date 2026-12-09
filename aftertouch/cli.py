"""Command line: run, verify, demos."""
import argparse
import importlib
import json
import sys
from pathlib import Path

from . import bundle
from .baselines import BASELINES
from .demos import export
from .env import AfterTouchEnv
from .episodes import PAIRS_PER_SUITE, SPLITS, SUITES, make_split
from .pixels import PixelReference
from .remote import RemotePolicy
from .runner import run_episode
from .scoring import score, to_markdown

POLICIES = {**BASELINES, PixelReference.name: PixelReference}


def _policy(args):
    if args.url:
        return RemotePolicy(args.url, args.name or "remote")
    if args.policy in POLICIES:
        return POLICIES[args.policy]()
    if ":" in args.policy:
        module, cls = args.policy.split(":", 1)
        return getattr(importlib.import_module(module), cls)()
    sys.exit(f"unknown policy {args.policy!r}; use one of {', '.join(POLICIES)} or module:Class")


def cmd_run(args):
    policy = _policy(args)
    # State-driven baselines ignore images, so skip rendering for them.
    env = AfterTouchEnv(render=not (policy.privileged or args.policy in ("noop", "random-actions")))
    rollouts = []
    for ep in make_split(args.split, args.suites, args.pairs, args.salt):
        r = run_episode(env, policy, ep, args.seed)
        rollouts.append(r)
        if args.verbose:
            print(f"{ep.id}: {'pass' if r.grade.success else 'fail'}", flush=True)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        bundle.save(args.out, rollouts, policy, args.split, args.pairs, args.salt, args.seed, args.suites)
    scored = score({(r.episode.suite, r.episode.pair, r.episode.twin): r.grade for r in rollouts})
    label = f"{policy.name} (reads simulator state)" if policy.privileged else policy.name
    print(to_markdown(label, scored))


def cmd_verify(args):
    problems, scored, meta = bundle.verify(args.bundle)
    if args.json:
        print(json.dumps({"problems": problems, "policy": meta["policy"], **scored}, indent=2))
    else:
        print(to_markdown(f"{meta['policy']}, recomputed by replay", scored))
        for p in problems:
            print(f"PROBLEM: {p}")
        print("REJECTED" if problems else "VERIFIED")
    sys.exit(1 if problems else 0)


def cmd_demos(args):
    env, out, n = AfterTouchEnv(), Path(args.out), 0
    out.mkdir(parents=True, exist_ok=True)
    for ep in make_split("train", args.suites, args.pairs):
        n += export(env, ep, out / (ep.id.replace("/", "_") + ".npz"))
    print(f"wrote {n} demonstrations to {out}")


def main(argv=None):
    p = argparse.ArgumentParser(prog="aftertouch")
    sub = p.add_subparsers(required=True)

    def common(q, pairs):
        q.add_argument("--suites", nargs="+", choices=SUITES, default=list(SUITES))
        q.add_argument("--pairs", type=int, default=pairs, help="twin pairs per suite")

    run = sub.add_parser("run", help="evaluate a policy")
    which = run.add_mutually_exclusive_group(required=True)
    which.add_argument("--policy", help=f"{', '.join(POLICIES)}, or module:Class")
    which.add_argument("--url", help="address of a policy server")
    run.add_argument("--name", help="label for a remote policy")
    run.add_argument("--split", choices=SPLITS, default="test")
    run.add_argument("--salt", default="", help="secret string that derives a held-out episode set")
    run.add_argument("--seed", type=int, default=0)
    run.add_argument("--out", help="write a result bundle here (.npz)")
    run.add_argument("--verbose", action="store_true")
    common(run, PAIRS_PER_SUITE)
    run.set_defaults(func=cmd_run)

    ver = sub.add_parser("verify", help="replay a result bundle and recompute its score")
    ver.add_argument("bundle")
    ver.add_argument("--json", action="store_true")
    ver.set_defaults(func=cmd_verify)

    demo = sub.add_parser("demos", help="export oracle demonstrations from the train split")
    demo.add_argument("--out", required=True)
    common(demo, 2)
    demo.set_defaults(func=cmd_demos)

    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
