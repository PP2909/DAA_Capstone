"""Sorting algorithms (Phase 2): Merge Sort (used), Insertion and Quick Sort (baselines)."""
import random
from typing import Callable, Sequence, Tuple

from .models import Parcel


def parcel_key(p: Parcel) -> Tuple[int, int]:
    """Sort key: higher priority first, then earlier deadline first."""
    return (-p.priority, p.deadline)


def merge_sort(items: Sequence, key: Callable = lambda x: x) -> list:
    """Stable Merge Sort.  Time O(n log n) in best/average/WORST case, space O(n).
    Chosen as the main sort because it is stable (equal parcels keep arrival order)
    and has no O(n^2) worst case."""
    if len(items) <= 1:
        return list(items)
    mid = len(items) // 2
    left = merge_sort(items[:mid], key)
    right = merge_sort(items[mid:], key)
    merged, i, j = [], 0, 0
    while i < len(left) and j < len(right):
        if key(left[i]) <= key(right[j]):          # '<=' keeps the sort stable
            merged.append(left[i]); i += 1
        else:
            merged.append(right[j]); j += 1
    merged.extend(left[i:])
    merged.extend(right[j:])
    return merged


def insertion_sort(items: Sequence, key: Callable = lambda x: x) -> list:
    """Insertion Sort - O(n^2) worst/average, O(n) best. Used only as a baseline."""
    a = list(items)
    for i in range(1, len(a)):
        cur, j = a[i], i - 1
        while j >= 0 and key(a[j]) > key(cur):
            a[j + 1] = a[j]
            j -= 1
        a[j + 1] = cur
    return a


def quick_sort(items: Sequence, key: Callable = lambda x: x) -> list:
    """Quick Sort (random pivot, 3-way partition). O(n log n) average, O(n^2) worst. Baseline."""
    a = list(items)
    if len(a) <= 1:
        return a
    pivot = key(a[random.randrange(len(a))])
    less = [x for x in a if key(x) < pivot]
    equal = [x for x in a if key(x) == pivot]
    more = [x for x in a if key(x) > pivot]
    return quick_sort(less, key) + equal + quick_sort(more, key)
