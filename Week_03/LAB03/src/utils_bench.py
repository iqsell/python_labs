from __future__ import annotations
from typing import Callable, Any, Dict
import statistics as stats
import timeit


def bench_timer(fn: Callable[[], Any], repeat: int = 5, number: int = 1) -> Dict[str, Any]:
    """Return min/median/mean/max over repeats for fn() executed `number` times."""
    times = timeit.repeat(fn, repeat=repeat, number=number)
    return {
        "n": repeat,
        "min_s": min(times),
        "median_s": stats.median(times),
        "mean_s": stats.mean(times),
        "max_s": max(times)
    }
