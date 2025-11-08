import pandas as pd
import polars as pl
import numpy as np
from pathlib import Path

# Загрузка данных
NYC_ONE = Path("data/raw/nyc_taxi_2022.parquet")
ZONES_ONE = Path("data/raw/taxi_zones.parquet")

print("=== Загрузка данных для Task B (JOIN) ===")
taxi_pd = pd.read_parquet(NYC_ONE, engine="pyarrow")
zones_pd = pd.read_parquet(ZONES_ONE, engine="pyarrow")
taxi_pl = pl.read_parquet(NYC_ONE)
zones_pl = pl.read_parquet(ZONES_ONE)

print(f"Размер taxi_pd: {taxi_pd.shape}")
print(f"Размер zones_pd: {zones_pd.shape}")
print(f"Размер taxi_pl: {taxi_pl.shape}")
print(f"Размер zones_pl: {zones_pl.shape}")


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


# Task B: JOIN операции
def taskB_pandas(pdf: pd.DataFrame, zones: pd.DataFrame) -> pd.DataFrame:
    print("Выполнение Task B в pandas (JOIN)...")
    tmp = pdf.assign(fare_per_km=lambda d: d["fare_amount"] / d["trip_distance"]) \
        .merge(zones, left_on="PULocationID", right_on="LocationID", how="left")
    cols = ["tpep_pickup_datetime", "PULocationID", "Zone", "fare_per_km"]
    return tmp[cols]


def taskB_polars(pldf: pl.DataFrame, zones: pl.DataFrame) -> pl.DataFrame:
    print("Выполнение Task B в polars (JOIN)...")
    tmp = (
        pldf.with_columns(
            fare_per_km=pl.col("fare_amount") / pl.col("trip_distance")
        ).join(zones, left_on="PULocationID", right_on="LocationID", how="left")
        .select(["tpep_pickup_datetime", "PULocationID", "Zone", "fare_per_km"])
    )
    return tmp


# Выполнение JOIN операций
print("=== Выполнение Task B (JOIN) ===")
res_pd_B = taskB_pandas(taxi_pd, zones_pd)
res_pl_B = taskB_polars(taxi_pl, zones_pl)

print("\n=== Сравнение результатов JOIN ===")
quick_info_pandas(res_pd_B, "taskB pandas")
quick_info_polars(res_pl_B, "taskB polars")

# Проверка эквивалентности для подмножества (для скорости)
print("Проверка эквивалентности для первых 10000 строк...")
assert_equivalent_tables(res_pd_B.head(10000), res_pl_B.head(10000), sort_by=["tpep_pickup_datetime", "PULocationID"])
print("Эквивалентность taskB OK ✅")

# Анализ JOIN операций
print("\n=== Анализ JOIN операций ===")
print("Тип JOIN: LEFT JOIN")
print("Ключи:")
print("  - taxi.PULocationID → zones.LocationID")
print("  - Тип связи: many-to-one")

# Статистика JOIN
print("\n=== Статистика JOIN ===")
print(f"Исходные данные:")
print(f"  - Такси: {len(taxi_pd)} записей")
print(f"  - Зоны: {len(zones_pd)} записей")

print(f"\nРезультаты JOIN:")
print(f"  - Pandas: {len(res_pd_B)} записей")
print(f"  - Polars: {res_pl_B.height} записей")

# Проверка пропущенных значений
print(f"\nПропущенные значения в Zone:")
print(f"  - Pandas: {res_pd_B['Zone'].isna().sum()} пропусков")
print(f"  - Polars: {res_pl_B['Zone'].null_count()} пропусков")

# Примеры JOIN результатов
print("\n=== Примеры JOIN результатов ===")
print("Pandas (первые 5 строк с Zone):")
print(res_pd_B[res_pd_B['Zone'].notna()].head())
print("\nPolars (первые 5 строк с Zone):")
print(res_pl_B.filter(pl.col('Zone').is_not_null()).head())

# Проверка уникальных зон
print(f"\nУникальные зоны в результатах:")
print(f"  - Pandas: {res_pd_B['Zone'].nunique()} уникальных зон")
print(f"  - Polars: {res_pl_B['Zone'].n_unique()} уникальных зон")
