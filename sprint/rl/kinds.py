"""The kinds of opponent a learning seat can face in training."""
from __future__ import annotations

SELF, SNAPSHOT, IMITATION, PUNISHER = range(4)
KINDS = ("self", "snapshot", "imitation", "punisher")
