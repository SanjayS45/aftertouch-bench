"""Group success, confidence intervals and the report."""
from collections import defaultdict
from math import sqrt

from .episodes import HISTORY_SUITES, SUITES

CONTROL_FLOOR = 0.5
CELLS = {(h, r) for h in (0, 1) for r in (0, 1)}


def wilson(k, n, z=1.96):
    """95% Wilson interval for k successes out of n."""
    if n == 0:
        return (0.0, 1.0)
    p, d = k / n, 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / d, z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, mid - half), min(1.0, mid + half))


def _rate(k, n):
    return {"solved": k, "total": n, "rate": k / n if n else 0.0, "ci95": list(wilson(k, n))}


def score(results):
    """`results` maps (suite, group, history, reveal) to a Grade. Groups must be complete."""
    by_suite = defaultdict(dict)
    for (suite, group, history, reveal), g in results.items():
        by_suite[suite].setdefault(group, {})[history, reveal] = g
    suites = {}
    for suite in SUITES:
        if suite not in by_suite:
            continue
        groups = by_suite[suite]
        if any(set(x) != CELLS for x in groups.values()):
            raise ValueError(f"{suite} has an incomplete group")
        grades = [g for x in groups.values() for g in x.values()]
        suites[suite] = {
            "group": _rate(sum(all(g.success for g in x.values()) for x in groups.values()), len(groups)),
            "episode": _rate(sum(g.success for g in grades), len(grades)),
            "episodes_with_missed": sum(bool(g.missed) for g in grades),
            "episodes_with_wrongly_binned": sum(bool(g.wrongly_binned) for g in grades),
            "episodes_with_displaced": sum(bool(g.displaced) for g in grades),
        }
    out = {"suites": suites, "headline": None, "interpretable": None}
    if all(s in suites for s in SUITES):
        out["headline"] = sum(suites[s]["group"]["rate"] for s in HISTORY_SUITES) / len(HISTORY_SUITES)
        out["interpretable"] = suites["control"]["group"]["rate"] >= CONTROL_FLOOR
    return out


def to_markdown(name, scored):
    lines = [f"### {name}", "", "| Suite | Group success (95% CI) | Episode success | Missed | Wrongly binned | Displaced |",
             "|---|---|---|---|---|---|"]
    for suite, s in scored["suites"].items():
        t, e = s["group"], s["episode"]
        lo, hi = t["ci95"]
        lines.append(
            f"| `{suite}` | {t['solved']}/{t['total']} ({lo:.0%} to {hi:.0%}) | {e['solved']}/{e['total']} "
            f"| {s['episodes_with_missed']} | {s['episodes_with_wrongly_binned']} | {s['episodes_with_displaced']} |")
    if scored["headline"] is not None:
        lines += ["", f"**Headline (mean group success, history suites): {scored['headline']:.1%}**"]
        if not scored["interpretable"]:
            lines.append(f"\n`control` group success is below {CONTROL_FLOOR:.0%}. This policy has not shown the "
                         "motor skill the task needs, so its history scores say nothing about memory.")
    return "\n".join(lines) + "\n"
