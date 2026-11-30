# Smart Courier Planning System (DAA Capstone)

Given parcels and delivery points, the system produces (1) a priority-sorted parcel list, (2) the
optimal set of parcels for one van trip, and (3) an ordered delivery route with total length.

| Step | Algorithm | Complexity |
|------|-----------|------------|
| Prioritise parcels | Merge Sort (stable) | O(n log n) |
| Fill the van | 0/1 Knapsack - Dynamic Programming | O(n·W) |
| Road distances | Dijkstra (binary heap) | O((V+E) log V) per source |
| Delivery order | Nearest-Neighbour TSP approximation (+ optional 2-opt) | O(k²) |

## Files
- `src/models.py` - `Parcel` and `Graph` (adjacency list)
- `src/sorting.py` - Merge Sort (used), Insertion / Quick Sort (baselines)
- `src/knapsack.py` - 0/1 Knapsack DP (used), greedy (baseline)
- `src/graph.py` - Dijkstra, path reconstruction, distance matrix
- `src/tsp.py` - Nearest-Neighbour, 2-opt, brute force, route expansion
- `src/planner.py` - full pipeline (`plan_trip`, `plan_all_trips`)
- `src/generators.py` - random road graph / parcel generators
- `main.py` - demo (prints trace, saves `outputs/route_map.png`)
- `benchmark.py` - runtime tests (saves `outputs/runtime_chart.png`)
- `tests/test_planner.py` - 13 correctness tests
- `make_report.py`, `terminal_shots.py` - build the PDF report

## Run
```
python main.py
python -m unittest discover -s tests -v
python benchmark.py
```
Requires Python 3.8+; `matplotlib` for charts, `reportlab` only for the report.
