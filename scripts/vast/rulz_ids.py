"""What an instance id is, for one cloud provider. A Fleet and a SendManager have one provider and one of these objects
(`ids`), so they never see two kinds of id. Another provider's object must give:

- parse(v): the one form an id has in memory and in the state files, the same for every spelling of it (a dict key is
  str() of it). It raises ValueError for an id of another provider: a wrong id must never look like "not found",
  which reads as "that machine is gone".
- sort(v): a key for sorted(); it takes an id and an id's text alike.
- path(v): the id as a Windows file or folder name (no colon).

Standard library only."""
from __future__ import annotations


class VastIds:
    """vast.ai: a whole number."""

    parse = staticmethod(int)
    sort = staticmethod(int)
    path = staticmethod(str)


VAST = VastIds()
