"""What an instance id is, for one cloud provider. A Fleet and a SendManager have one provider and one of these objects
(`ids`), so they never see two kinds of id. Another provider's object must give:

- parse(v): the one form an id has in memory and in the state files, the same for every spelling of it (a dict key is
  str() of it). It raises ValueError for an id of another provider: a wrong id must never look like "not found",
  which reads as "that machine is gone".
- sort(v): a key for sorted(); it takes an id and an id's text alike.
- path(v): the id as a Windows file or folder name (no colon).

Standard library only."""
from __future__ import annotations

import re


class VastIds:
    """vast.ai: a whole number."""

    parse = staticmethod(int)
    sort = staticmethod(int)
    path = staticmethod(str)


VAST = VastIds()


class SaladIds:
    """SaladCloud: `salad:<container group name>`, a text that no vast.ai manager takes (docs/saladcloud-plan.md)."""

    PREFIX = "salad:"
    NAME = re.compile(r"[a-z][a-z0-9-]{0,61}[a-z0-9]")  # as SaladCloud's API takes a group's name

    def parse(self, v) -> str:
        if not isinstance(v, str) or not v.startswith(self.PREFIX) or not self.NAME.fullmatch(v[len(self.PREFIX):]):
            raise ValueError(f"not a SaladCloud id (salad:<group name>): {str(v)[:80]!r}")
        return v

    sort = parse

    def name(self, v) -> str:
        return self.parse(v)[len(self.PREFIX):]

    def path(self, v) -> str:
        return f"salad-{self.name(v)}"


SALAD = SaladIds()
