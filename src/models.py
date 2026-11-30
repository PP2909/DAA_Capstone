"""Data model: Parcel and Graph (adjacency list)."""
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple


@dataclass(frozen=True)
class Parcel:
    """A parcel to be delivered.

    pid       unique id
    weight    integer weight in kg (integer is required by the DP table)
    priority  1 (low) .. 5 (express)
    deadline  hours from now by which it must be delivered
    dest      graph node id of the customer's delivery point
    """
    pid: int
    weight: int
    priority: int
    deadline: int
    dest: int

    @property
    def value(self) -> int:
        """Benefit of loading this parcel now (used as knapsack 'value').

        Priority dominates (10 points per level); tight deadlines add up to 24
        extra points, so an urgent parcel is always worth more than a relaxed one
        of the same priority.
        """
        return self.priority * 10 + max(0, 24 - self.deadline)


class Graph:
    """Undirected weighted graph stored as an adjacency list.
    adj[u] = [(v, weight), ...]      Space O(V + E)
    """

    def __init__(self) -> None:
        self.adj: Dict[int, List[Tuple[int, float]]] = {}
        self.pos: Dict[int, Tuple[float, float]] = {}   # optional (x, y) for plotting
        self.names: Dict[int, str] = {}                 # optional labels

    def add_node(self, u: int, pos: Optional[Tuple[float, float]] = None, name: str = "") -> None:
        self.adj.setdefault(u, [])
        if pos is not None:
            self.pos[u] = pos
        if name:
            self.names[u] = name

    def add_edge(self, u: int, v: int, w: float) -> None:
        self.add_node(u)
        self.add_node(v)
        self.adj[u].append((v, w))
        self.adj[v].append((u, w))

    @property
    def num_nodes(self) -> int:
        return len(self.adj)

    @property
    def num_edges(self) -> int:
        return sum(len(v) for v in self.adj.values()) // 2

    def label(self, u: int) -> str:
        return self.names.get(u, str(u))
