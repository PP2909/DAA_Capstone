"""Graph algorithms (Phase 3): Dijkstra, path reconstruction, distance matrix."""
import heapq
from typing import Dict, List, Optional, Sequence

from .models import Graph

INF = float("inf")


def dijkstra(graph: Graph, src: int):
    """Dijkstra with a binary min-heap. Time O((V + E) log V). Needs non-negative weights.
    Returns (dist, prev) where prev[v] is the previous node on the shortest path src -> v."""
    dist = {u: INF for u in graph.adj}
    prev: Dict[int, Optional[int]] = {u: None for u in graph.adj}
    dist[src] = 0.0
    heap = [(0.0, src)]
    while heap:
        d, u = heapq.heappop(heap)
        if d > dist[u]:                 # stale heap entry (lazy deletion)
            continue
        for v, w in graph.adj[u]:
            nd = d + w
            if nd < dist[v]:
                dist[v] = nd
                prev[v] = u
                heapq.heappush(heap, (nd, v))
    return dist, prev


def reconstruct_path(prev: Dict[int, Optional[int]], src: int, dst: int) -> List[int]:
    """Follow prev[] pointers backwards from dst to src."""
    path, u = [], dst
    while u is not None:
        path.append(u)
        if u == src:
            break
        u = prev[u]
    path.reverse()
    return path if path and path[0] == src else []


def build_distance_matrix(graph: Graph, points: Sequence[int]):
    """Run Dijkstra once from every point of interest (depot + stops).
    Returns (dm, prevs): dm[a][b] = shortest road distance, prevs[a] = predecessor map."""
    dm, prevs = {}, {}
    for a in points:
        dist, prev = dijkstra(graph, a)
        dm[a] = {b: dist[b] for b in points}
        prevs[a] = prev
    return dm, prevs
