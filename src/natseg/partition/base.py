"""The partitioner interface (spec 5.5).

Each partitioner groups the nodes of one constraint unit's dual graph into
PSUs. v1 has only :class:`natseg.partition.greedy.GreedyPartitioner`; METIS and
ReCom will implement the same protocol.
"""

from __future__ import annotations

from typing import Protocol

from natseg.config import NatsegConfig
from natseg.graph import DualGraph


class Partitioner(Protocol):
    """Groups the nodes of one unit's dual graph into PSUs (spec 5.5).

    Returns node -> label. Nodes with the same label form one PSU. Labels
    are only meaningful within the call; ``natseg.merge.merge_blocks`` turns
    them into the ``{constraint_unit_id}-{sequence}`` ids. Every node of
    ``graph.graph`` must get a label. ``config`` gives ``run.seed`` and
    ``boundaries.max_strength``; the size limits come from ``graph.limits``.
    """

    def partition(self, graph: DualGraph, config: NatsegConfig) -> dict[int, int]: ...
