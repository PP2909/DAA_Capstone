"""0/1 Knapsack (Phase 2): Dynamic Programming (used) and greedy (baseline)."""
from typing import Sequence

from .models import Parcel


def knapsack_dp(parcels: Sequence[Parcel], capacity: int):
    """0/1 Knapsack by Dynamic Programming.

    dp[i][c] = best total value using the first i parcels with capacity c
    dp[i][c] = max( dp[i-1][c],                      # skip parcel i
                    dp[i-1][c-w_i] + v_i  if w_i<=c )  # take parcel i
    Time O(n * W), space O(n * W) (the full table is kept so we can back-track
    and show it as evidence).

    Returns (best_value, chosen_parcels, dp_table).
    """
    n = len(parcels)
    dp = [[0] * (capacity + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        w, v = parcels[i - 1].weight, parcels[i - 1].value
        prev, row = dp[i - 1], dp[i]
        for c in range(capacity + 1):
            row[c] = prev[c]
            if w <= c and prev[c - w] + v > row[c]:
                row[c] = prev[c - w] + v
    # Back-track to recover WHICH parcels were taken
    chosen, c = [], capacity
    for i in range(n, 0, -1):
        if dp[i][c] != dp[i - 1][c]:
            chosen.append(parcels[i - 1])
            c -= parcels[i - 1].weight
    chosen.reverse()
    return dp[n][capacity], chosen, dp


def knapsack_greedy(parcels: Sequence[Parcel], capacity: int):
    """Greedy by value/weight ratio. O(n log n) but NOT always optimal. Baseline for Phase 4."""
    chosen, load, total = [], 0, 0
    for p in sorted(parcels, key=lambda p: p.value / p.weight, reverse=True):
        if load + p.weight <= capacity:
            chosen.append(p); load += p.weight; total += p.value
    return total, chosen
