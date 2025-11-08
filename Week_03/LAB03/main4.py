import pandas as pd
import polars as pl
import numpy as np
from pathlib import Path

# Загрузка данных
NYC_ONE = Path("data/raw/nyc_taxi_2022.parquet")
taxi_pd = pd.read_parquet(NYC_ONE, engine="pyarrow")
taxi_pl = pl.read_parquet(NYC_ONE)

print("=== Загрузка данных для Task A ===")
print(f"Размер taxi_pd: {taxi_pd.shape}")
print(f"Размер taxi_pl: {taxi_pl.shape}")


# Вспомогательные функции для отображения информации
def quick_info_pandas(df: pd.DataFrame, name: str = "pandas"):
    print(f"=== {name} ===")
    print(f"Форма: {df.shape}")
    print("Первые 3 строки:")
    print(df.head(3))
    print("Типы данных:")
    print(df.dtypes)
    print()


def quick_info_polars(df: pl.DataFrame, name: str = "polars"):
    print(f"=== {name} ===")
    print(f"Форма: {df.shape}")
    print("Первые 3 строки:")
    print(df.head(3))
    print("Схема данных:")
    print(df.schema)
    print()


# Функция для проверки эквивалентности
def assert_equivalent_tables(pd_df: pd.DataFrame, pl_df, sort_by: list = None, rtol=1e-6, atol=1e-6):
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


# Task A: фильтрация, новая колонка, группировка и сортировка

def taskA_pandas(pdf: pd.DataFrame) -> pd.DataFrame:
    print("Выполнение Task A в pandas...")
    mask = pdf["trip_distance"] > 2
    res = (
        pdf.loc[mask]
        .assign(fare_per_km=lambda d: d["fare_amount"] / d["trip_distance"])
        .groupby("passenger_count", as_index=False)
        .agg(avg_fare_per_km=("fare_per_km", "mean"))
        .sort_values("avg_fare_per_km", ascending=False)
    )
    return res


def taskA_polars_eager(pldf: pl.DataFrame) -> pl.DataFrame:
    print("Выполнение Task A в polars (eager)...")
    df = (
        pldf
        .filter(pl.col("trip_distance") > 2)
        .with_columns((pl.col("fare_amount") / pl.col("trip_distance")).alias("fare_per_km"))
    )
    # Проверяем доступные методы для совместимости с разными версиями polars
    if hasattr(df, "group_by"):
        df = df.group_by("passenger_count").agg(pl.mean("fare_per_km").alias("avg_fare_per_km"))
    else:
        df = df.groupby("passenger_count").agg(pl.mean("fare_per_km").alias("avg_fare_per_km"))
    return df.sort("avg_fare_per_km", descending=True)


# Выполнение и проверка
print("=== Выполнение Task A ===")
res_pd_A = taskA_pandas(taxi_pd)
res_pl_A = taskA_polars_eager(taxi_pl)

print("\nРезультаты:")
quick_info_pandas(res_pd_A, "taskA pandas")
quick_info_polars(res_pl_A, "taskA polars eager")

print("Проверка эквивалентности...")
assert_equivalent_tables(res_pd_A, res_pl_A, sort_by=["passenger_count"])
print("Эквивалентность taskA OK ✅")

# Дополнительная информация о результатах
print("\n=== Статистика результатов ===")
print("Pandas результат:")
print(f"  - Количество групп: {len(res_pd_A)}")
print(f"  - Диапазон passenger_count: {res_pd_A['passenger_count'].min()} - {res_pd_A['passenger_count'].max()}")
print(
    f"  - Диапазон avg_fare_per_km: {res_pd_A['avg_fare_per_km'].min():.2f} - {res_pd_A['avg_fare_per_km'].max():.2f}")

print("Polars результат:")
print(f"  - Количество групп: {res_pl_A.height}")
print(f"  - Диапазон passenger_count: {res_pl_A['passenger_count'].min()} - {res_pl_A['passenger_count'].max()}")
print(
    f"  - Диапазон avg_fare_per_km: {res_pl_A['avg_fare_per_km'].min():.2f} - {res_pl_A['avg_fare_per_km'].max():.2f}")
