"""Full pipeline: sort -> knapsack -> Dijkstra -> Nearest-Neighbour."""
import time
from typing import Dict, List, Sequence

from .graph import build_distance_matrix
from .knapsack import knapsack_dp
from .models import Graph, Parcel
from .sorting import merge_sort, parcel_key
from .tsp import expand_route, nearest_neighbor_route, two_opt


def plan_trip(parcels: Sequence[Parcel], graph: Graph, depot: int, capacity: int,
              use_two_opt: bool = False) -> dict:
    """Plan ONE delivery trip. Returns a dict with every intermediate result + step timings."""
    t = {}

    t0 = time.perf_counter()
    sorted_parcels = merge_sort(parcels, parcel_key)                       # Step 1
    t["sort"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    eligible = [p for p in sorted_parcels if p.weight <= capacity]
    value, chosen, dp = knapsack_dp(eligible, capacity)                    # Step 2
    t["knapsack"] = time.perf_counter() - t0

    stops = sorted({p.dest for p in chosen if p.dest != depot})            # unique stops
    t0 = time.perf_counter()
    dm, prevs = build_distance_matrix(graph, [depot, *stops])              # Step 3
    t["dijkstra"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    order, length = nearest_neighbor_route(depot, stops, dm)               # Step 4
    t["nn_tsp"] = time.perf_counter() - t0
    if use_two_opt:
        t0 = time.perf_counter()
        order, length = two_opt(order, dm)
        t["two_opt"] = time.perf_counter() - t0

    return {
        "sorted": sorted_parcels, "chosen": chosen, "value": value,
        "load": sum(p.weight for p in chosen), "capacity": capacity,
        "leftover": [p for p in sorted_parcels if p not in chosen],
        "stops": stops, "dm": dm, "order": order, "length": length,
        "full_path": expand_route(order, prevs), "dp": dp, "timings": t,
    }


def plan_all_trips(parcels: Sequence[Parcel], graph: Graph, depot: int, capacity: int,
                   use_two_opt: bool = False) -> List[dict]:
    """Repeat plan_trip until every deliverable parcel has been assigned to a trip."""
    remaining = [p for p in parcels if p.weight <= capacity]
    trips = []
    while remaining:
        trip = plan_trip(remaining, graph, depot, capacity, use_two_opt)
        if not trip["chosen"]:
            break
        trips.append(trip)
        taken = {p.pid for p in trip["chosen"]}
        remaining = [p for p in remaining if p.pid not in taken]
    return trips


def eta_report(trip: dict, parcels_by_stop: Dict[int, List[Parcel]], speed: float = 40.0):
    """Arrival time at each stop (distance / speed) and whether each parcel meets its deadline."""
    rows, clock = [], 0.0
    order, dm = trip["order"], trip["dm"]
    for a, b in zip(order, order[1:]):
        clock += dm[a][b] / speed
        for p in parcels_by_stop.get(b, []):
            if b != order[0]:
                rows.append((p.pid, b, clock, p.deadline, clock <= p.deadline))
    return rows
