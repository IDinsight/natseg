"""Greedy partitioner, the v1 default (spec 5.5).

Repeatedly take the smallest component below ``target.min`` and merge it with
one allowed neighbour (one not separated by a barrier), chosen in this order:

(a) among neighbours whose merged size stays at or below ``target.max`` and
    whose merged area stays at or below ``target.max_area_km2`` (if set), the
    one across the weakest boundary;
(a') if there are none, the same ignoring the area cap;
(b) if there are still none, the neighbour across the weakest boundary
    regardless of size, giving an ``oversize`` PSU.

The strength of the boundary between two components is the strongest s_ij
among the block edges they share. Pass-through links (spec 5.6) are used only
when a component has no direct allowed neighbour, under the same rules. Stop
when no component is under-size, or when the only under-size components have
no allowed neighbour; those become ``undersize_isolated``. Ties go to a
random rank fixed by ``run.seed`` (``natseg.graph.tie_ranks``).
"""

from __future__ import annotations

import heapq
import math

from natseg.config import NatsegConfig
from natseg.graph import DualGraph, cut_cost, tie_ranks

# root -> neighbouring root -> strength of the boundary between them.
_Table = dict[int, dict[int, int]]


def _merge_table(t: _Table, r: int, o: int) -> None:
    """Fold root ``o``'s boundaries into root ``r``'s, in place.

    A merged component's border is the union of its members' borders, so its
    boundary with a neighbour is the strongest of the two members' boundaries
    with it (spec 5.5; for links, spec 5.6).
    """
    old = t.pop(o)
    t[r].pop(o, None)
    for d, st in old.items():
        if d == r:
            continue
        t[r][d] = max(t[r].get(d, st), st)
        del t[d][o]
        t[d][r] = t[r][d]


class GreedyPartitioner:
    """Smallest-first greedy merging of undersize components (spec 5.5).

    Stateless: :meth:`partition` builds everything it needs locally, so one
    instance can be reused across units.
    """

    def partition(self, graph: DualGraph, config: NatsegConfig) -> dict[int, int]:
        """Label every node of ``graph.graph``; the label is its component's root node."""
        g = graph.graph
        lim = graph.limits
        s_max = config.boundaries.max_strength
        rank = tie_ranks(g.nodes, config.run.seed)

        # All state is keyed by the component's root node; a node is a root
        # iff it is a key of `members`.
        members: dict[int, set[int]] = {v: {v} for v in g.nodes}
        node_size: dict[int, float] = {v: float(g.nodes[v]["size"]) for v in g.nodes}
        size = dict(node_size)
        area: dict[int, float] = {v: float(g.nodes[v]["area_m2"]) for v in g.nodes}
        nbr: _Table = {v: {} for v in g.nodes}
        for u, v, st in g.edges(data="strength"):
            nbr[u][v] = nbr[v][u] = int(st)
        link: _Table = {v: {} for v in g.nodes}
        for (u, v), st in graph.links.items():
            link[u][v] = link[v][u] = max(link[u].get(v, st), st)
        # Barrier separation per component, so the cross-component barrier
        # check (spec 5.5: a barrier may end partway across a unit) is one
        # set lookup instead of a scan over every member.
        bar: dict[int, set[int]] = {v: set(graph.barrier_nbrs.get(v, ())) for v in g.nodes}

        def total(*roots: int) -> float:
            # math.fsum is exactly rounded, so a component's size does not
            # depend on the order its nodes merged in, and it equals the
            # size_est natseg.merge reports for the PSU (also an fsum over
            # these node sizes). A running `+=` can land one ulp on the other
            # side of `min` or `max` from that reported size.
            return math.fsum(node_size[v] for r in roots for v in members[r])

        def choose(a: int, cands: dict[int, int]) -> int:
            # Weakest boundary = highest cut cost; ties go to the lowest rank.
            def key(c: int) -> tuple[int, int]:
                return (-cut_cost(cands[c], s_max), rank[c])

            # ASSUMPTION: sizes are compared as summed, with no tolerance:
            # undersize is `< min`, a merge fits at `<= max` ("stays at or
            # below", spec 5.5; decision M3-10).
            fits = [c for c in cands if total(a, c) <= lim.max]
            if lim.max_area_km2 is None:
                fits_area = fits
            else:
                cap = lim.max_area_km2 * 1e6
                fits_area = [c for c in fits if area[a] + area[c] <= cap]
            pool = fits_area or fits or list(cands)  # rules (a), (a'), (b)
            return min(pool, key=key)

        def merge(a: int, c: int) -> int:
            # The lower rank becomes the root, so a component's rank is the
            # lowest rank among its members (stable tie-breaking as it grows).
            r, o = (a, c) if rank[a] < rank[c] else (c, a)
            members[r] |= members.pop(o)
            size.pop(o)
            size[r] = total(r)
            area[r] += area.pop(o)
            _merge_table(nbr, r, o)
            _merge_table(link, r, o)
            old_bar = bar.pop(o)
            bar[r] |= old_bar
            for d in old_bar:
                bar[d].discard(o)
                bar[d].add(r)
            return r

        # Min-heap on (size, rank): the smallest undersize component first,
        # ties to the lowest rank.
        heap = [(size[v], rank[v], v) for v in g.nodes if size[v] < lim.min]
        heapq.heapify(heap)
        while heap:
            s, _, a = heapq.heappop(heap)
            # Stale entry: `a` has merged away, or grown (sizes only grow, and
            # a grown root was pushed again with its new size).
            if a not in members or size[a] != s:
                continue
            cands = {c: st for c, st in nbr[a].items() if c not in bar[a]}
            if not cands:
                # Links only when there is no direct allowed neighbour (spec 5.6).
                cands = {c: st for c, st in link[a].items() if c not in bar[a]}
            if not cands:
                # undersize_isolated. Permanent: merges elsewhere only relabel
                # a's neighbours, and a relabelled barrier-separated neighbour
                # stays in bar[a], so nothing new can become allowed.
                continue
            r = merge(a, choose(a, cands))
            if size[r] < lim.min:
                heapq.heappush(heap, (size[r], rank[r], r))

        return {v: root for root, ms in members.items() for v in ms}
