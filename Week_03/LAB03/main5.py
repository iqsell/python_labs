import pandas as pd
import polars as pl
import numpy as np
from pathlib import Path

# Загрузка данных
NYC_ONE = Path("data/raw/nyc_taxi_2022.parquet")
taxi_pd = pd.read_parquet(NYC_ONE, engine="pyarrow")

print("=== Загрузка данных для Task A Lazy ===")
print(f"Размер taxi_pd: {taxi_pd.shape}")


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


# Task A в pandas для сравнения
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


# Task A в Polars Lazy режиме
def taskA_polars_lazy_scan(path_glob_or_file) -> pl.DataFrame:
    print("Выполнение Task A в polars (lazy)...")
    lf = (
        pl.scan_parquet(str(path_glob_or_file))
        .filter(pl.col("trip_distance") > 2)
        .with_columns(fare_per_km=pl.col("fare_amount") / pl.col("trip_distance"))
        .group_by("passenger_count")
        .agg(pl.mean("fare_per_km").alias("avg_fare_per_km"))
        .sort("avg_fare_per_km", descending=True)
    )
    print("План выполнения Lazy:")
    print(lf.explain())  # инспекция плана
    return lf.collect()


# Выполнение обеих версий
print("=== Выполнение Task A в Pandas ===")
res_pd_A = taskA_pandas(taxi_pd)

print("\n=== Выполнение Task A в Polars Lazy ===")
res_pl_A_lazy = taskA_polars_lazy_scan(NYC_ONE)

print("\n=== Сравнение результатов ===")
quick_info_pandas(res_pd_A, "taskA pandas")
quick_info_polars(res_pl_A_lazy, "taskA polars lazy")

print("Проверка эквивалентности...")
assert_equivalent_tables(res_pd_A, res_pl_A_lazy, sort_by=["passenger_count"])
print("Эквивалентность taskA lazy OK ✅")

# Анализ преимуществ lazy режима
print("\n=== Анализ Lazy режима ===")
print("Преимущества Lazy режима:")
print("1. Оптимизация запроса до выполнения")
print("2. Predicate pushdown - фильтрация на уровне чтения")
print("3. Projection pushdown - чтение только нужных колонок")
print("4. Параллельное выполнение операций")

# Пример анализа плана выполнения
print("\n=== Детальный анализ плана выполнения ===")
lf_analysis = (
    pl.scan_parquet(str(NYC_ONE))
    .filter(pl.col("trip_distance") > 2)
    .with_columns(fare_per_km=pl.col("fare_amount") / pl.col("trip_distance"))
    .group_by("passenger_count")
    .agg(pl.mean("fare_per_km").alias("avg_fare_per_km"))
)

print("Упрощенный план:")
print(lf_analysis.explain())

# Сравнение размеров результатов
print("\n=== Сравнение размеров результатов ===")
print(f"Pandas результат: {res_pd_A.shape}")
print(f"Polars Lazy результат: {res_pl_A_lazy.shape}")

# Проверка конкретных значений
print("\n=== Проверка конкретных значений ===")
print("Pandas (первые 5 строк):")
print(res_pd_A.head())
print("\nPolars Lazy (первые 5 строк):")
print(res_pl_A_lazy.head())
