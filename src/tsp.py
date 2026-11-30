"""TSP route planning (Phase 3): Nearest-Neighbour, 2-opt, brute force, route expansion."""
import itertools
from typing import List, Sequence, Tuple

from .graph import reconstruct_path

INF = float("inf")


def route_length(order: Sequence[int], dm) -> float:
    return sum(dm[order[i]][order[i + 1]] for i in range(len(order) - 1))


def nearest_neighbor_route(depot: int, stops: Sequence[int], dm):
    """Nearest-Neighbour heuristic for TSP. Time O(k^2) for k stops.
    Start at depot, repeatedly go to the closest unvisited stop, finally return to depot.
    Not optimal - it is an approximation (tour can be much longer than the best)."""
    unvisited, order, cur = set(stops), [depot], depot
    while unvisited:
        nxt = min(unvisited, key=lambda s: dm[cur][s])
        order.append(nxt)
        unvisited.remove(nxt)
        cur = nxt
    order.append(depot)
    return order, route_length(order, dm)


def two_opt(order: Sequence[int], dm):
    """2-opt local search: reverse a segment whenever that shortens the tour.
    Used as the 'future optimisation' in Phase 4. O(k^2) per pass."""
    best = list(order)
    improved = True
    while improved:
        improved = False
        for i in range(1, len(best) - 2):
            for j in range(i + 1, len(best) - 1):
                a, b, c, d = best[i - 1], best[i], best[j], best[j + 1]
                if dm[a][c] + dm[b][d] < dm[a][b] + dm[c][d] - 1e-9:
                    best[i:j + 1] = reversed(best[i:j + 1])
                    improved = True
    return best, route_length(best, dm)


def brute_force_tsp(depot: int, stops: Sequence[int], dm):
    """Exact TSP by trying all k! orders. Only for k <= 9. Used to measure NN quality."""
    best_order, best_len = None, INF
    for perm in itertools.permutations(stops):
        order = [depot, *perm, depot]
        length = route_length(order, dm)
        if length < best_len:
            best_order, best_len = order, length
    return best_order, best_len


def expand_route(order: Sequence[int], prevs) -> List[int]:
    """Replace each leg (a -> b) of the TSP order by the actual road path found by Dijkstra."""
    full = [order[0]]
    for a, b in zip(order, order[1:]):
        full.extend(reconstruct_path(prevs[a], a, b)[1:])
    return full
