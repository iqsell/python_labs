import pandas as pd
import polars as pl
import numpy as np
from pathlib import Path

# Загрузка данных
NYC_ONE = Path("data/raw/nyc_taxi_2022.parquet")

print("=== Загрузка данных для Task C (Window) ===")
taxi_pd = pd.read_parquet(NYC_ONE, engine="pyarrow")
taxi_pl = pl.read_parquet(NYC_ONE)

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


# Task C: Window операции (z-score по группам)
def taskC_pandas(pdf: pd.DataFrame) -> pd.DataFrame:
    print("Выполнение Task C в pandas (Window operations)...")
    g = pdf.groupby("passenger_count")
    z = (pdf["fare_amount"] - g["fare_amount"].transform("mean")) / g["fare_amount"].transform("std")
    out = pdf[["passenger_count", "fare_amount"]].copy()
    out["z"] = z
    return out


def taskC_polars(pldf: pl.DataFrame) -> pl.DataFrame:
    print("Выполнение Task C в polars (Window operations)...")
    out = pldf.select([
        pl.col("passenger_count"),
        pl.col("fare_amount"),
        ((pl.col("fare_amount") - pl.mean("fare_amount").over("passenger_count")) /
         pl.std("fare_amount").over("passenger_count")).alias("z")
    ])
    return out


# Выполнение Window операций
print("=== Выполнение Task C (Window) ===")
res_pd_C = taskC_pandas(taxi_pd)
res_pl_C = taskC_polars(taxi_pl)

print("\n=== Сравнение результатов Window ===")
quick_info_pandas(res_pd_C, "taskC pandas")
quick_info_polars(res_pl_C, "taskC polars")

# Проверка эквивалентности для подмножества (для скорости)
n = min(10000, len(res_pd_C), len(res_pl_C))
print(f"Проверка эквивалентности для первых {n} строк...")
assert_equivalent_tables(
    res_pd_C.sort_values(["passenger_count", "fare_amount"]).head(n),
    res_pl_C.sort(["passenger_count", "fare_amount"]).head(n),
    sort_by=["passenger_count", "fare_amount"]
)
print("Эквивалентность taskC OK ✅")

# Проверка статистики z-score
print("\n=== Проверка статистики z-score ===")
san_pd = res_pd_C.groupby("passenger_count")["z"].mean().round(3)
san_pl = res_pl_C.group_by("passenger_count").agg(pl.mean("z").alias("mz")).sort("passenger_count")

print("Средние значения z по группам (pandas):")
print(san_pd)
print("\nСредние значения z по группам (polars):")
print(san_pl)

# Анализ Window операций
print("\n=== Анализ Window операций ===")
print("Операция: Z-score нормализация по группам")
print("Формула: z = (x - μ) / σ")
print("Группировка: по passenger_count")
print("Цель: стандартизация fare_amount внутри каждой группы")

# Дополнительная статистика
print("\n=== Дополнительная статистика ===")
print("Описательная статистика z-score (pandas):")
print(res_pd_C["z"].describe())
print("\nОписательная статистика z-score (polars):")
print(res_pl_C["z"].describe())

# Проверка распределения z-score
print("\n=== Проверка распределения z-score ===")
print("Теоретически z-score должен иметь:")
print("  - Среднее ≈ 0")
print("  - Стандартное отклонение ≈ 1")

z_mean_pd = res_pd_C["z"].mean()
z_std_pd = res_pd_C["z"].std()
z_mean_pl = res_pl_C["z"].mean()
z_std_pl = res_pl_C["z"].std()

print(f"\nPandas:")
print(f"  - Среднее z: {z_mean_pd:.4f}")
print(f"  - Стандартное отклонение z: {z_std_pd:.4f}")

print(f"\nPolars:")
print(f"  - Среднее z: {z_mean_pl:.4f}")
print(f"  - Стандартное отклонение z: {z_std_pl:.4f}")

# Примеры вычислений для конкретной группы
print("\n=== Пример вычислений для passenger_count = 1 ===")
group_1_pd = res_pd_C[res_pd_C["passenger_count"] == 1]
group_1_pl = res_pl_C.filter(pl.col("passenger_count") == 1)

print(f"Pandas - записей в группе 1: {len(group_1_pd)}")
print(f"Polars - записей в группе 1: {group_1_pl.height}")

if len(group_1_pd) > 0:
    print(f"Pandas - среднее fare_amount в группе 1: {group_1_pd['fare_amount'].mean():.2f}")
    print(f"Polars - среднее fare_amount в группе 1: {group_1_pl['fare_amount'].mean():.2f}")
