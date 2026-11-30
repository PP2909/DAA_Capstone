"""
benchmark.py - Phase 4: performance testing.
Run:  python benchmark.py     -> outputs/benchmark_results.json, runtime_chart.png, step_breakdown.png
"""
import json
import math
import os
import random
import statistics
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src import *

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
os.makedirs(OUT, exist_ok=True)


def timeit(fn, repeats: int = 3) -> float:
    """Best-of-N wall-clock time in seconds (best-of reduces OS noise)."""
    best = INF
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t0)
    return best


def euclid_matrix(k: int, seed: int):
    rng = random.Random(seed)
    pts = {i: (rng.uniform(0, 100), rng.uniform(0, 100)) for i in range(k + 1)}
    return {a: {b: math.dist(pts[a], pts[b]) for b in pts} for a in pts}


def main() -> None:
    res = {}

    # ---- A. Sorting: n = 100 .. 5000 ------------------------------------------------
    sizes = [100, 500, 1000, 2000, 5000]
    res["sort_sizes"] = sizes
    res["sort"] = {"merge": [], "quick": [], "insertion": []}
    for n in sizes:
        ps = random_parcels(n, 50, seed=n)
        res["sort"]["merge"].append(timeit(lambda: merge_sort(ps, parcel_key)))
        res["sort"]["quick"].append(timeit(lambda: quick_sort(ps, parcel_key)))
        res["sort"]["insertion"].append(timeit(lambda: insertion_sort(ps, parcel_key), repeats=1))
        print(f"sort n={n}: " + ", ".join(f"{k}={v[-1]*1000:.2f}ms" for k, v in res["sort"].items()))

    # ---- B. Knapsack: vary n (W=100) and vary W (n=300) -------------------------------
    kn_n = [50, 100, 200, 500, 1000, 2000]
    res["knap_n"] = kn_n
    res["knap_by_n"] = []
    for n in kn_n:
        ps = random_parcels(n, 50, seed=n)
        res["knap_by_n"].append(timeit(lambda: knapsack_dp(ps, 100)))
    kn_w = [50, 100, 200, 500, 1000, 2000]
    res["knap_w"] = kn_w
    res["knap_by_w"] = []
    ps = random_parcels(300, 50, seed=7)
    for w in kn_w:
        res["knap_by_w"].append(timeit(lambda: knapsack_dp(ps, w)))
    print("knapsack by n:", [f"{t*1000:.1f}ms" for t in res["knap_by_n"]])
    print("knapsack by W:", [f"{t*1000:.1f}ms" for t in res["knap_by_w"]])

    # ---- C. Dijkstra single-source: V = 100 .. 5000 -----------------------------------
    vs = [100, 500, 1000, 2000, 5000]
    res["dij_v"], res["dij"], res["dij_e"] = vs, [], []
    for v in vs:
        g = random_graph(v, seed=v)
        res["dij_e"].append(g.num_edges)
        res["dij"].append(timeit(lambda: dijkstra(g, 0)))
    print("dijkstra:", [f"{t*1000:.1f}ms" for t in res["dij"]])

    # ---- D. NN-TSP: k = 10 .. 500 stops -----------------------------------------------
    ks = [10, 50, 100, 200, 500, 1000]
    res["tsp_k"], res["nn"], res["two_opt"] = ks, [], []
    for k in ks:
        dm = euclid_matrix(k, seed=k)
        stops = list(range(1, k + 1))
        res["nn"].append(timeit(lambda: nearest_neighbor_route(0, stops, dm)))
        if k <= 200:
            order, _ = nearest_neighbor_route(0, stops, dm)
            res["two_opt"].append(timeit(lambda: two_opt(order, dm), repeats=1))
    print("nn:", [f"{t*1000:.2f}ms" for t in res["nn"]])
    print("2opt:", [f"{t*1000:.1f}ms" for t in res["two_opt"]])

    # ---- E. Solution QUALITY (approximation evidence) ----------------------------------
    ratios = []
    for seed in range(40):
        dm = euclid_matrix(8, seed=seed)
        stops = list(range(1, 9))
        _, nn = nearest_neighbor_route(0, stops, dm)
        _, opt = brute_force_tsp(0, stops, dm)
        ratios.append(nn / opt)
    res["nn_ratio"] = {"mean": statistics.mean(ratios), "max": max(ratios), "min": min(ratios),
                       "n_instances": len(ratios), "stops": 8}
    gains = []
    for seed in range(20):
        dm = euclid_matrix(50, seed=seed)
        o, l1 = nearest_neighbor_route(0, list(range(1, 51)), dm)
        _, l2 = two_opt(o, dm)
        gains.append(100 * (l1 - l2) / l1)
    res["two_opt_gain_pct"] = {"mean": statistics.mean(gains), "max": max(gains), "stops": 50}
    gaps, worse = [], 0
    for seed in range(200):
        ps = random_parcels(30, 40, seed=seed)
        dpv = knapsack_dp(ps, 50)[0]
        gv = knapsack_greedy(ps, 50)[0]
        gaps.append(100 * (dpv - gv) / dpv)
        worse += gv < dpv
    res["greedy_gap_pct"] = {"mean": statistics.mean(gaps), "max": max(gaps),
                             "instances_greedy_worse": worse, "n_instances": 200}
    print("quality:", res["nn_ratio"], res["two_opt_gain_pct"], res["greedy_gap_pct"])

    # ---- F. End-to-end: three dataset sizes ---------------------------------------------
    datasets = {"Small (20 parcels, 30 nodes)": (20, 30), "Medium (300 parcels, 300 nodes)": (300, 300),
                "Large (3000 parcels, 2000 nodes)": (3000, 2000)}
    res["e2e"] = {}
    for name, (n, v) in datasets.items():
        g, ps = random_graph(v, seed=11), random_parcels(n, v, seed=11)
        best = None
        for _ in range(3):
            trip = plan_trip(ps, g, 0, 100)
            if best is None or sum(trip["timings"].values()) < sum(best["timings"].values()):
                best = trip
        res["e2e"][name] = {"timings": best["timings"], "stops": len(best["stops"]),
                            "chosen": len(best["chosen"]), "value": best["value"],
                            "load": best["load"], "length": best["length"]}
        all_t0 = time.perf_counter()
        trips = plan_all_trips(ps, g, 0, 100)
        res["e2e"][name]["all_trips"] = len(trips)
        res["e2e"][name]["all_trips_seconds"] = time.perf_counter() - all_t0
        print(name, res["e2e"][name])

    with open(os.path.join(OUT, "benchmark_results.json"), "w") as f:
        json.dump(res, f, indent=2)

    # ----------------------------- CHARTS ---------------------------------------------
    fig, ax = plt.subplots(2, 3, figsize=(15, 8))
    a = ax[0, 0]
    for k, c in zip(("insertion", "quick", "merge"), ("#d62728", "#ff7f0e", "#1f77b4")):
        a.plot(sizes, [t * 1000 for t in res["sort"][k]], "o-", label=k, color=c)
    a.set(title="Sorting parcels", xlabel="parcels (n)", ylabel="time (ms)")
    a.legend()
    ax[0, 1].plot(kn_n, [t * 1000 for t in res["knap_by_n"]], "o-", color="#2ca02c")
    ax[0, 1].set(title="Knapsack DP vs n  (W = 100)", xlabel="parcels (n)", ylabel="time (ms)")
    ax[0, 2].plot(kn_w, [t * 1000 for t in res["knap_by_w"]], "o-", color="#2ca02c")
    ax[0, 2].set(title="Knapsack DP vs W  (n = 300)", xlabel="capacity (W)", ylabel="time (ms)")
    ax[1, 0].plot(vs, [t * 1000 for t in res["dij"]], "o-", color="#9467bd")
    ax[1, 0].set(title="Dijkstra (single source)", xlabel="graph nodes (V)", ylabel="time (ms)")
    ax[1, 1].plot(ks, [t * 1000 for t in res["nn"]], "o-", color="#8c564b", label="Nearest-Neighbour")
    ax[1, 1].plot(ks[:len(res["two_opt"])], [t * 1000 for t in res["two_opt"]], "s--", color="#e377c2",
                  label="2-opt refinement")
    ax[1, 1].set(title="TSP heuristics", xlabel="stops (k)", ylabel="time (ms)")
    ax[1, 1].legend()
    names = list(res["e2e"])
    steps = ["sort", "knapsack", "dijkstra", "nn_tsp"]
    width = 0.2
    for i, s in enumerate(steps):
        ax[1, 2].bar([x + i * width for x in range(len(names))],
                     [res["e2e"][nm]["timings"][s] * 1000 for nm in names], width, label=s)
    ax[1, 2].set_xticks([x + 1.5 * width for x in range(len(names))])
    ax[1, 2].set_xticklabels(["Small", "Medium", "Large"])
    ax[1, 2].set(title="One trip: time per step", ylabel="time (ms, log)", yscale="log")
    ax[1, 2].legend()
    for a in ax.flat:
        a.grid(alpha=0.3)
    fig.suptitle("Runtime of the major steps as input size grows", fontsize=14)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "runtime_chart.png"), dpi=130)
    plt.close(fig)
    print("charts saved")


if __name__ == "__main__":
    main()
