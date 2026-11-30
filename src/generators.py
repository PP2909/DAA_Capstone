"""Random test-data generators (road graph and parcels)."""
import math
import random
from typing import List

from .models import Graph, Parcel


def random_graph(n_nodes: int, seed: int = 1, extra_neighbors: int = 3) -> Graph:
    """Connected random road network on a 100x100 map.
    Step 1: connect every node to its nearest earlier node (guarantees connectivity).
    Step 2: connect each node to its `extra_neighbors` nearest nodes (adds alternative roads)."""
    rng = random.Random(seed)
    g = Graph()
    pts = [(rng.uniform(0, 100), rng.uniform(0, 100)) for _ in range(n_nodes)]
    for i, p in enumerate(pts):
        g.add_node(i, pos=p)
    seen = set()

    def link(i: int, j: int) -> None:
        if i != j and (min(i, j), max(i, j)) not in seen:
            seen.add((min(i, j), max(i, j)))
            g.add_edge(i, j, round(math.dist(pts[i], pts[j]) * rng.uniform(1.0, 1.3), 2))

    for i in range(1, n_nodes):
        link(i, min(range(i), key=lambda j: math.dist(pts[i], pts[j])))
    for i in range(n_nodes):
        near = sorted(range(n_nodes), key=lambda j: math.dist(pts[i], pts[j]))[1:extra_neighbors + 1]
        for j in near:
            link(i, j)
    return g


def random_parcels(n: int, n_nodes: int, seed: int = 1, max_weight: int = 15) -> List[Parcel]:
    """n random parcels; destinations are nodes 1..n_nodes-1 (node 0 is the depot)."""
    rng = random.Random(seed)
    return [Parcel(i + 1, rng.randint(1, max_weight), rng.randint(1, 5),
                   rng.randint(2, 48), rng.randint(1, n_nodes - 1)) for i in range(n)]
