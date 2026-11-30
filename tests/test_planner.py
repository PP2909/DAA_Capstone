"""Correctness tests.  Run:  python -m unittest discover -s tests -v"""
import itertools
import os
import random
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import *  # noqa: E402


def brute_force_knapsack(parcels, cap):
    best = 0
    for r in range(len(parcels) + 1):
        for combo in itertools.combinations(parcels, r):
            if sum(p.weight for p in combo) <= cap:
                best = max(best, sum(p.value for p in combo))
    return best


def floyd_warshall(g):
    d = {u: {v: INF for v in g.adj} for u in g.adj}
    for u in g.adj:
        d[u][u] = 0
        for v, w in g.adj[u]:
            d[u][v] = min(d[u][v], w)
    for k in g.adj:
        for i in g.adj:
            for j in g.adj:
                if d[i][k] + d[k][j] < d[i][j]:
                    d[i][j] = d[i][k] + d[k][j]
    return d


class TestSorting(unittest.TestCase):
    def test_all_sorts_agree_with_python_sorted(self):
        parcels = random_parcels(200, 30, seed=5)
        expected = sorted(parcels, key=parcel_key)
        self.assertEqual([p.pid for p in merge_sort(parcels, parcel_key)], [p.pid for p in expected])
        self.assertEqual([parcel_key(p) for p in insertion_sort(parcels, parcel_key)],
                         [parcel_key(p) for p in expected])
        self.assertEqual([parcel_key(p) for p in quick_sort(parcels, parcel_key)],
                         [parcel_key(p) for p in expected])

    def test_merge_sort_is_stable(self):
        a = [Parcel(1, 1, 3, 5, 1), Parcel(2, 1, 3, 5, 1), Parcel(3, 1, 3, 5, 1)]
        self.assertEqual([p.pid for p in merge_sort(a, parcel_key)], [1, 2, 3])

    def test_empty_and_single(self):
        self.assertEqual(merge_sort([], parcel_key), [])
        p = Parcel(1, 1, 1, 1, 1)
        self.assertEqual(merge_sort([p], parcel_key), [p])


class TestKnapsack(unittest.TestCase):
    def test_dp_matches_brute_force(self):
        for seed in range(30):
            parcels = random_parcels(10, 12, seed=seed, max_weight=10)
            cap = 25
            value, chosen, _ = knapsack_dp(parcels, cap)
            self.assertEqual(value, brute_force_knapsack(parcels, cap))
            self.assertLessEqual(sum(p.weight for p in chosen), cap)
            self.assertEqual(sum(p.value for p in chosen), value)

    def test_greedy_never_beats_dp(self):
        for seed in range(30):
            parcels = random_parcels(15, 12, seed=seed)
            self.assertLessEqual(knapsack_greedy(parcels, 30)[0], knapsack_dp(parcels, 30)[0])

    def test_nothing_fits(self):
        value, chosen, _ = knapsack_dp([Parcel(1, 50, 5, 1, 1)], 10)
        self.assertEqual((value, chosen), (0, []))


class TestGraph(unittest.TestCase):
    def test_dijkstra_matches_floyd_warshall(self):
        for seed in range(5):
            g = random_graph(25, seed=seed)
            fw = floyd_warshall(g)
            for src in (0, 7, 24):
                dist, _ = dijkstra(g, src)
                for v in g.adj:
                    self.assertAlmostEqual(dist[v], fw[src][v], places=6)

    def test_path_length_equals_distance(self):
        g = random_graph(30, seed=2)
        dist, prev = dijkstra(g, 0)
        path = reconstruct_path(prev, 0, 17)
        weights = {(u, v): w for u in g.adj for v, w in g.adj[u]}
        total = sum(min(w for x, w in g.adj[a] if x == b) for a, b in zip(path, path[1:]))
        self.assertAlmostEqual(total, dist[17], places=6)


class TestRoute(unittest.TestCase):
    def setUp(self):
        self.g = random_graph(40, seed=3)
        self.stops = [3, 9, 14, 22, 30, 35]
        self.dm, self.prevs = build_distance_matrix(self.g, [0, *self.stops])

    def test_nn_visits_every_stop_once_and_returns(self):
        order, length = nearest_neighbor_route(0, self.stops, self.dm)
        self.assertEqual(order[0], 0)
        self.assertEqual(order[-1], 0)
        self.assertEqual(sorted(order[1:-1]), sorted(self.stops))
        self.assertAlmostEqual(length, route_length(order, self.dm))

    def test_nn_not_better_than_optimal(self):
        _, nn = nearest_neighbor_route(0, self.stops, self.dm)
        _, opt = brute_force_tsp(0, self.stops, self.dm)
        self.assertGreaterEqual(nn + 1e-9, opt)

    def test_two_opt_never_worse(self):
        order, length = nearest_neighbor_route(0, self.stops, self.dm)
        _, improved = two_opt(order, self.dm)
        self.assertLessEqual(improved, length + 1e-9)

    def test_full_path_is_connected_walk(self):
        order, _ = nearest_neighbor_route(0, self.stops, self.dm)
        path = expand_route(order, self.prevs)
        for a, b in zip(path, path[1:]):
            self.assertIn(b, [v for v, _ in self.g.adj[a]])
        for s in self.stops:
            self.assertIn(s, path)


class TestPipeline(unittest.TestCase):
    def test_trip_respects_capacity_and_all_trips_cover_parcels(self):
        g = random_graph(60, seed=4)
        parcels = random_parcels(80, 60, seed=4)
        trips = plan_all_trips(parcels, g, 0, capacity=60)
        ids = [p.pid for t in trips for p in t["chosen"]]
        self.assertEqual(len(ids), len(set(ids)))              # no parcel loaded twice
        self.assertEqual(len(ids), len(parcels))               # every parcel delivered
        for t in trips:
            self.assertLessEqual(t["load"], 60)


if __name__ == "__main__":
    unittest.main()
