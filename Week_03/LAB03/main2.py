from typing import Callable, Dict, Any, Tuple, Optional
import timeit
import pandas as pd
import pylab as pl
import stats
import numpy as np


def mem_pandas(df: pd.DataFrame) -> int:
    return int(df.memory_usage(deep=True).sum())


def mem_polars(df: pd.DataFrame) -> int:
    tbl = df.to_arrow()
    total = 0
    for col in tbl.columns:
        if hasattr(col, "chunks"):
            for chunk in col.chunks:
                for buf in chunk.buffers():
                    if buf is not None:
                        total += buf.size
        else:
            for buf in col.buffers():
                if buf is not None:
                    total += buf.size
    return int(total)


def quick_info_pandas(df: pd.DataFrame, name: str = "pandas"):
    print(f"=== {name} === shape={df.shape} mem={mem_pandas(df) / 1e6:.3f} MB")
    print("Первые 3 строки:")
    print(df.head(3))
    print("Типы данных:")
    print(df.dtypes)
    print()


def quick_info_polars(df: pd.DataFrame, name: str = "polars"):
    print(f"=== {name} === shape={df.shape} mem≈{mem_polars(df) / 1e6:.3f} MB")
    print("Первые 3 строки:")
    print(df.head(3))
    print("Схема данных:")
    print(df.schema)
    print()


def bench_timer(fn: Callable[[], Any], repeat: int = 5, number: int = 1) -> Dict[str, Any]:
    times = timeit.repeat(fn, repeat=repeat, number=number)
    return {
        "n": repeat,
        "min_s": min(times),
        "median_s": stats.median(times),
        "mean_s": stats.mean(times),
        "max_s": max(times)
    }


def assert_equivalent_tables(pd_df: pd.DataFrame, pl_df, sort_by: Optional[list] = None, rtol=1e-6, atol=1e-6):
    a = pd_df.copy()
    if isinstance(pl_df, pd.DataFrame):
        b = pl_df.copy()
    else:
        try:
            b = pl_df.to_pandas(use_pyarrow_extension_array=True).copy()
        except Exception:
            try:
                b = pl_df.to_pandas().copy()
            except Exception as e:
                raise TypeError("Second argument must be Polars/Pandas/Arrow table-like") from e
    if sort_by:
        a = a.sort_values(sort_by).reset_index(drop=True)
        b = b.sort_values(sort_by).reset_index(drop=True)
    assert a.shape == b.shape, f"shapes differ: {a.shape} vs {b.shape}"
    for col in a.columns:
        if col not in b.columns:
            raise AssertionError(f"missing column in Polars: {col}")
        s1, s2 = a[col], b[col]
        try:
            c1 = pd.to_numeric(s1)
            c2 = pd.to_numeric(s2)
            mask = ~(c1.isna() & c2.isna())
            np.testing.assert_allclose(c1[mask], c2[mask], rtol=rtol, atol=atol)
        except Exception:
            pd.testing.assert_series_equal(s1.astype('string'), s2.astype('string'), check_names=False)
    return True


print("Вспомогательные функции готовы ✅")
