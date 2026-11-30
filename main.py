"""
main.py - Demonstration of the Smart Courier Planning System.
Run:  python main.py        (prints an output trace and saves outputs/route_map.png)
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src import *

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
os.makedirs(OUT, exist_ok=True)


def build_demo_graph() -> Graph:
    """Small illustrative road network (distances in km are approximate, for demonstration)."""
    places = {0: ("Warehouse (Dwarka)", (1, 4)), 1: ("Janakpuri", (3, 5.5)), 2: ("Rajouri Garden", (5, 7)),
              3: ("Karol Bagh", (7, 8.5)), 4: ("Connaught Place", (9, 7.5)), 5: ("Lajpat Nagar", (11, 4.5)),
              6: ("Saket", (8, 2)), 7: ("Nehru Place", (10.5, 2.5)), 8: ("Vasant Kunj", (4.5, 1)),
              9: ("Hauz Khas", (6.5, 4))}
    g = Graph()
    for u, (name, pos) in places.items():
        g.add_node(u, pos=pos, name=name)
    for u, v, w in [(0, 1, 7), (0, 8, 9), (1, 2, 5), (1, 9, 12), (2, 3, 6), (2, 9, 10), (3, 4, 4),
                    (4, 5, 7), (4, 9, 9), (5, 7, 4), (5, 6, 8), (6, 7, 6), (6, 8, 6), (6, 9, 5), (8, 9, 8)]:
        g.add_edge(u, v, w)
    return g


def demo_parcels():
    # Parcel(pid, weight_kg, priority, deadline_h, dest_node)
    data = [(1, 5, 5, 4, 4), (2, 8, 3, 10, 6), (3, 3, 4, 6, 2), (4, 6, 2, 24, 5), (5, 4, 5, 3, 9),
            (6, 7, 1, 48, 8), (7, 2, 3, 12, 1), (8, 9, 4, 8, 7), (9, 5, 2, 20, 3), (10, 4, 3, 16, 9)]
    return [Parcel(*row) for row in data]


def plot_route(g: Graph, trip: dict, path: str) -> None:
    fig, ax = plt.subplots(figsize=(8, 6))
    for u in g.adj:
        for v, w in g.adj[u]:
            if u < v:
                (x1, y1), (x2, y2) = g.pos[u], g.pos[v]
                ax.plot([x1, x2], [y1, y2], color="#bbbbbb", lw=1, zorder=1)
                ax.text((x1 + x2) / 2, (y1 + y2) / 2, f"{w:g}", fontsize=7, color="#777777")
    fp = trip["full_path"]
    for a, b in zip(fp, fp[1:]):
        (x1, y1), (x2, y2) = g.pos[a], g.pos[b]
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), zorder=3,
                    arrowprops=dict(arrowstyle="->", color="#d62728", lw=2, shrinkA=8, shrinkB=8))
    for u in g.adj:
        color = "#2ca02c" if u == trip["order"][0] else ("#1f77b4" if u in trip["stops"] else "#dddddd")
        ax.scatter(*g.pos[u], s=420, color=color, zorder=4, edgecolor="k")
        ax.text(g.pos[u][0], g.pos[u][1], str(u), ha="center", va="center", fontsize=9,
                color="white" if u in trip["stops"] or u == 0 else "black", zorder=5)
        ax.text(g.pos[u][0], g.pos[u][1] - 0.55, g.label(u), ha="center", fontsize=7)
    ax.set_title(f"Delivery route (NN-TSP over Dijkstra distances)  |  length = {trip['length']:.1f} km\n"
                 "green = warehouse, blue = delivery stops, red arrows = driving path")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    g, parcels, CAP = build_demo_graph(), demo_parcels(), 20
    print("=" * 70)
    print("SMART COURIER PLANNER - DEMO")
    print("=" * 70)
    print(f"Graph: {g.num_nodes} nodes, {g.num_edges} edges | Van capacity: {CAP} kg\n")

    print("INPUT PARCELS (arrival order)")
    print(f"{'ID':>3} {'kg':>3} {'prio':>4} {'deadline':>8} {'dest':>5} {'value':>5}")
    for p in parcels:
        print(f"{p.pid:>3} {p.weight:>3} {p.priority:>4} {p.deadline:>7}h {p.dest:>5} {p.value:>5}")

    trip = plan_trip(parcels, g, 0, CAP)

    print("\nPHASE 2a - SORTED BY PRIORITY (desc) THEN DEADLINE (asc)  [Merge Sort]")
    print("  order:", [p.pid for p in trip["sorted"]])

    print("\nPHASE 2b - KNAPSACK DP TABLE (rows = first i parcels, columns = capacity 0..20)")
    print("      cap: " + " ".join(f"{c:>3}" for c in range(CAP + 1)))
    for i, row in enumerate(trip["dp"]):
        label = "none" if i == 0 else f"P{trip['sorted'][i - 1].pid}"
        print(f"{label:>9}: " + " ".join(f"{v:>3}" for v in row))
    print(f"\n  Best value = {trip['value']}, load = {trip['load']}/{CAP} kg")
    print("  Selected parcels:", [p.pid for p in trip["chosen"]])
    print("  Left for next trip:", [p.pid for p in trip["leftover"]])
    gv, gc = knapsack_greedy(trip["sorted"], CAP)
    print(f"  (Greedy ratio heuristic would give value {gv} with parcels {[p.pid for p in gc]})")

    print("\nPHASE 3a - DIJKSTRA SHORTEST PATHS FROM WAREHOUSE")
    dist, prev = dijkstra(g, 0)
    for s in trip["stops"]:
        path = reconstruct_path(prev, 0, s)
        print(f"  0 -> {s} ({g.label(s)}): {dist[s]:>5.1f} km via {' -> '.join(map(str, path))}")

    print("\nPHASE 3b - PAIRWISE SHORTEST-DISTANCE MATRIX (stops + depot)")
    pts = [0, *trip["stops"]]
    print("       " + " ".join(f"{b:>5}" for b in pts))
    for a in pts:
        print(f"  {a:>3}: " + " ".join(f"{trip['dm'][a][b]:>5.1f}" for b in pts))

    print("\nPHASE 3c - NEAREST-NEIGHBOUR TSP ROUTE")
    print("  stop order :", " -> ".join(g.label(u) for u in trip["order"]))
    print("  node order :", trip["order"])
    print(f"  route length (NN)       : {trip['length']:.1f} km")
    print("  full road path:", trip["full_path"])
    _, opt = brute_force_tsp(0, trip["stops"], trip["dm"])
    _, t2 = two_opt(trip["order"], trip["dm"])
    print(f"  optimal (brute force)   : {opt:.1f} km  -> NN is {trip['length'] / opt:.2f}x optimal")
    print(f"  after 2-opt improvement : {t2:.1f} km")

    by_stop = {}
    for p in trip["chosen"]:
        by_stop.setdefault(p.dest, []).append(p)
    print("\nDEADLINE CHECK (van speed 40 km/h)")
    for pid, stop, eta, dl, ok in eta_report(trip, by_stop):
        print(f"  parcel {pid:>2} at {g.label(stop):<16} ETA {eta:4.2f} h, deadline {dl:>2} h -> "
              f"{'OK' if ok else 'LATE'}")

    all_trips = plan_all_trips(parcels, g, 0, CAP)
    print(f"\nALL PARCELS NEED {len(all_trips)} TRIP(S):")
    for k, t in enumerate(all_trips, 1):
        print(f"  Trip {k}: parcels {[p.pid for p in t['chosen']]}, load {t['load']} kg, "
              f"route {t['order']}, length {t['length']:.1f} km")

    print("\nSTEP TIMINGS (this trip, seconds):", {k: f"{v:.6f}" for k, v in trip["timings"].items()})
    plot_route(g, trip, os.path.join(OUT, "route_map.png"))
    print("Saved outputs/route_map.png")


if __name__ == "__main__":
    main()
