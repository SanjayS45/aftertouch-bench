"""Ground truth: which items are contaminated, given the contacts that happened."""


def spread(contacts, source):
    """Contaminated objects after a time-ordered list of touching pairs.

    `contacts` holds (a, b) names. `source` is contaminated from the start.
    """
    dirty = {source}
    for a, b in contacts:
        if a in dirty or b in dirty:
            dirty.update((a, b))
    return dirty


class ContactLog:
    """Records each time an item starts touching a pad or another item."""

    def __init__(self, model):
        self.names = {}
        for g in range(model.ngeom):
            name = model.geom(g).name
            if name.startswith(("item", "pad")):
                self.names[g] = name
        self.active = set()
        self.events = []

    def update(self, data):
        now = set()
        for k in range(data.ncon):
            con = data.contact[k]
            a, b = self.names.get(con.geom1), self.names.get(con.geom2)
            if a and b and con.dist <= 0:
                now.add((min(a, b), max(a, b)))
        started = sorted(now - self.active)
        if started:
            # Pairs already touching can pass on what a new contact brings in,
            # so record them all again, until nothing more can change.
            self.events.extend(sorted(now) * len(now))
        self.active = now

    def pairs(self):
        """Contact events with immediate repeats removed."""
        out = []
        for e in self.events:
            if not out or out[-1] != e:
                out.append(e)
        return out
