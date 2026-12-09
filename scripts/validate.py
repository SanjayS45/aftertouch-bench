"""Check the benchmark itself, and write the evidence to results/validation.json.

1. baselines    every baseline on the full test split
2. held_out     the oracle on fresh salted episode sets
3. chance       the memoryless baseline over several seeds
4. repeats      the same recorded actions replayed many times, compared bit for bit
5. replay       the saved bundles re-verified from scratch
"""
import argparse
import hashlib
import json
import multiprocessing as mp
import os
import platform
import time
from pathlib import Path

import mujoco
import numpy as np

from aftertouch import bundle
from aftertouch.bundle import ActionReplay
from aftertouch.cli import POLICIES
from aftertouch.env import AfterTouchEnv
from aftertouch.episodes import HISTORY_SUITES, PAIRS_PER_SUITE, SUITES, make_pair, make_split
from aftertouch.runner import run_episode
from aftertouch.scoring import score

OUT = Path(__file__).resolve().parent.parent / "results"
SALTS = ("held-out-1", "held-out-2", "held-out-3")
_envs = {}


def env_for(render):
    if render not in _envs:
        _envs[render] = AfterTouchEnv(render=render)
    return _envs[render]


def rollout(job):
    name, ep, seed = job
    return run_episode(env_for(name == "pixel-reference"), POLICIES[name](), ep, seed)


def fingerprint(job):
    ep, actions = job
    env = env_for(False)
    g = run_episode(env, ActionReplay(actions), ep).grade
    return ep.id, g.success, hashlib.sha256(env.data.qpos.tobytes() + env.data.qvel.tobytes()).hexdigest(), os.getpid()


def scored(rollouts):
    return score({(r.episode.suite, r.episode.pair, r.episode.twin): r.grade for r in rollouts})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--pairs", type=int, default=PAIRS_PER_SUITE)
    p.add_argument("--repeats", type=int, default=200)
    args = p.parse_args()
    started, sims = time.time(), 0
    report = {"mujoco": mujoco.__version__, "numpy": np.__version__,
              "platform": f"{platform.system()} {platform.machine()}", "pairs_per_suite": args.pairs}
    test = make_split(pairs=args.pairs)
    # A new process every 100 jobs, so agreement is not just one process agreeing with itself.
    with mp.get_context("spawn").Pool(args.workers, maxtasksperchild=100) as pool:
        def run(name, episodes, seed=0):
            nonlocal sims
            sims += len(episodes)
            return pool.map(rollout, [(name, e, seed) for e in episodes], chunksize=1)

        report["baselines"] = {}
        for name, cls in POLICIES.items():
            rs = run(name, test)
            report["baselines"][name] = {"privileged": cls.privileged, **scored(rs)}
            if name in ("oracle", "pixel-reference"):
                bundle.save(OUT / f"{name}.npz", rs, cls(), "test", args.pairs)
            if name == "oracle":
                oracle = {r.episode.id: r for r in rs}
                report["max_oracle_steps"] = max(len(r.actions) for r in rs)
                report["max_snap_mm"] = 1000 * max(r.snap_distance for r in rs)
            print(name, report["baselines"][name]["headline"], f"{time.time() - started:.0f}s", flush=True)

        report["held_out"] = {}
        for salt in SALTS:
            rs = run("oracle", make_split(pairs=args.pairs, salt=salt))
            report["held_out"][salt] = {"solved": sum(r.grade.success for r in rs), "total": len(rs)}
        print("held_out", report["held_out"], flush=True)

        hist = [e for e in test if e.suite in HISTORY_SUITES]
        twins = eps = n_twins = 0
        for seed in range(1, 6):
            s = scored(run("memoryless-guess", hist, seed))["suites"].values()
            twins += sum(x["twin"]["solved"] for x in s)
            n_twins += sum(x["twin"]["total"] for x in s)
            eps += sum(x["episode"]["solved"] for x in s)
        report["chance"] = {"twin": [twins, n_twins], "episode": [eps, 2 * n_twins],
                            "expected_twin": 1 / 256, "expected_episode": 1 / 16}
        print("chance", report["chance"], flush=True)

        picks = [make_pair(s, 0)[t] for s in SUITES for t in (0, 1)]
        jobs = [(e, oracle[e.id].actions) for _ in range(args.repeats) for e in picks]
        seen = pool.map(fingerprint, jobs, chunksize=1)
        sims += len(jobs)
        report["repeats"] = {
            "episodes": len(picks), "repeats_each": args.repeats,
            "wrong_verdicts": sum(not ok for _, ok, _, _ in seen),
            "distinct_final_states": {e.id: len({h for i, _, h, _ in seen if i == e.id}) for e in picks},
            "processes": len({pid for *_, pid in seen}),
        }
        print("repeats", report["repeats"], flush=True)

        report["replay"] = {}
        for name in ("oracle", "pixel-reference"):
            problems, again, _ = bundle.verify(OUT / f"{name}.npz")
            sims += len(test)
            mine = {k: v for k, v in report["baselines"][name].items() if k != "privileged"}
            report["replay"][name] = {"problems": problems, "same_score": again == mine}
        print("replay", report["replay"], flush=True)
    report["simulated_episodes"], report["minutes"] = sims, round((time.time() - started) / 60, 1)
    (OUT / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print("done", sims, "episodes", report["minutes"], "minutes")


if __name__ == "__main__":
    main()
