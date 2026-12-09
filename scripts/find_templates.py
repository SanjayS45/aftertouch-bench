"""Find every 2x2 template for the order and chain suites by exhaustive search.

A template is two histories with the same contacts in different orders, and two
pads that could be named as contaminated. Writes aftertouch/templates.json.
"""
import json
from itertools import combinations, permutations
from pathlib import Path

from aftertouch.episodes import contaminated, direct_only, one_hop, order_blind

ORDER_CONTACTS = [((0, 0), (0, 1), (1, 1), (1, 2), (2, p)) for p in range(3)]
# item 0 - pad 0 - item 1 - pad 1 - item 2 - pad 2 - item 3
CHAIN_CONTACTS = [((0, 0), (1, 0), (1, 1), (2, 1), (2, 2), (3, 2))]


def search(contact_sets, deep):
    found = []
    for contacts in contact_sets:
        table = [(h, [(contaminated(h, p), direct_only(h, p), order_blind(h, p), one_hop(h, p))
                      for p in range(3)]) for h in permutations(contacts)]
        for (h, th), (g, tg) in combinations(table, 2):
            for p, q in combinations(range(3), 2):
                # Changing either the history or the named pad must change the answer.
                if th[p][0] == tg[p][0] or th[q][0] == tg[q][0] or th[p][0] == th[q][0] or tg[p][0] == tg[q][0]:
                    continue

                def solves(k, pad):
                    return th[pad][k] == th[pad][0] and tg[pad][k] == tg[pad][0]

                # Each shortcut must fail for both named pads.
                if any(solves(k, pad) for k in (1, 2) for pad in (p, q)):
                    continue
                if deep and any(solves(3, pad) for pad in (p, q)):
                    continue
                if not deep and not all(solves(3, pad) for pad in (p, q)):
                    continue
                found.append([h, g, [p, q]])
    return found


if __name__ == "__main__":
    out = {"order": search(ORDER_CONTACTS, False), "chain": search(CHAIN_CONTACTS, True)}
    path = Path(__file__).resolve().parent.parent / "aftertouch" / "templates.json"
    path.write_text(json.dumps(out, separators=(",", ":")) + "\n")
    print({k: len(v) for k, v in out.items()}, path.stat().st_size, "bytes")
