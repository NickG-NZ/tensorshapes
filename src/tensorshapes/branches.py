"""Branching on tensor *values* (``if torch.any(x < 0): raise ...``) with fake tensors, which have no values.

Each such branch site gets an assumed answer (initially True). When a run fails, the analyzer flips the most
recent unflipped assumption and tries again, so validation code takes the path that does not raise.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Iterator
from contextlib import contextmanager

import torch
from torch._subclasses.fake_tensor import DataDependentOutputException, FakeTensor
from torch.fx.experimental.symbolic_shapes import GuardOnDataDependentSymNode

Site = tuple[str, int]  # (file, line)
_DATA_DEPENDENT = (DataDependentOutputException, GuardOnDataDependentSymNode)


class BranchAssumptions:
    def __init__(self) -> None:
        self.values: dict[Site, bool] = {}
        self.flipped: set[Site] = set()
        self.taken: list[Site] = []

    def start_run(self) -> None:
        self.taken = []

    def decide(self, site: Site) -> bool:
        self.taken.append(site)
        return self.values.get(site, True)

    def flip_latest(self) -> bool:
        """Flip the most recent assumption not flipped yet; False when there is nothing left to try."""
        for site in reversed(self.taken):
            if site not in self.flipped:
                self.flipped.add(site)
                self.values[site] = not self.values.get(site, True)
                return True
        return False


_active: BranchAssumptions | None = None
_original_bool = torch.Tensor.__bool__


def _assuming_bool(self: torch.Tensor) -> bool:
    try:
        return _original_bool(self)
    except _DATA_DEPENDENT:
        if _active is None or not isinstance(self, FakeTensor):
            raise
        return _active.decide(_user_site())


_LIBRARY_DIRS = (os.path.dirname(torch.__file__), os.path.dirname(__file__))


def _user_site() -> Site:
    """The first frame outside torch and this package: the user's ``if`` that needed the value."""
    frame = sys._getframe(2)
    while frame.f_back is not None and frame.f_code.co_filename.startswith(_LIBRARY_DIRS):
        frame = frame.f_back
    return (frame.f_code.co_filename, frame.f_lineno)


@contextmanager
def assumed_branches(assumptions: BranchAssumptions) -> Iterator[None]:
    global _active
    previous, _active = _active, assumptions
    torch.Tensor.__bool__ = _assuming_bool
    try:
        yield
    finally:
        _active = previous
        torch.Tensor.__bool__ = _original_bool
