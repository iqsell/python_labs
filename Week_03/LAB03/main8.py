import pandas as pd
import polars as pl
import numpy as np
from pathlib import Path
import timeit
import statistics as stats
from typing import Dict, Any, Tuple, Callable

# Загрузка данных
NYC_ONE = Path("data/raw/nyc_taxi_2022.parquet")
ZONES_ONE = Path("data/raw/taxi_zones.parquet")

print("=== Загрузка данных для бенчмаркинга ===")
taxi_pd = pd.read_parquet(NYC_ONE, engine="pyarrow")
zones_pd = pd.read_parquet(ZONES_ONE, engine="pyarrow")
taxi_pl = pl.read_parquet(NYC_ONE)
zones_pl = pl.read_parquet(ZONES_ONE)

print(f"Размер taxi_pd: {taxi_pd.shape}")
print(f"Размер zones_pd: {zones_pd.shape}")
print(f"Размер taxi_pl: {taxi_pl.shape}")
print(f"Размер zones_pl: {zones_pl.shape}")


# Определение всех функций для бенчмаркинга
def taskA_pandas(pdf: pd.DataFrame) -> pd.DataFrame:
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
    df = (
        pldf
        .filter(pl.col("trip_distance") > 2)
        .with_columns((pl.col("fare_amount") / pl.col("trip_distance")).alias("fare_per_km"))
    )
    if hasattr(df, "group_by"):
        df = df.group_by("passenger_count").agg(pl.mean("fare_per_km").alias("avg_fare_per_km"))
    else:
        df = df.groupby("passenger_count").agg(pl.mean("fare_per_km").alias("avg_fare_per_km"))
    return df.sort("avg_fare_per_km", descending=True)


def taskA_polars_lazy_scan(path_glob_or_file) -> pl.DataFrame:
    lf = (
        pl.scan_parquet(str(path_glob_or_file))
        .filter(pl.col("trip_distance") > 2)
        .with_columns(fare_per_km=pl.col("fare_amount") / pl.col("trip_distance"))
        .group_by("passenger_count")
        .agg(pl.mean("fare_per_km").alias("avg_fare_per_km"))
        .sort("avg_fare_per_km", descending=True)
    )
    return lf.collect()


def taskB_pandas(pdf: pd.DataFrame, zones: pd.DataFrame) -> pd.DataFrame:
    tmp = pdf.assign(fare_per_km=lambda d: d["fare_amount"] / d["trip_distance"]) \
        .merge(zones, left_on="PULocationID", right_on="LocationID", how="left")
    cols = ["tpep_pickup_datetime", "PULocationID", "Zone", "fare_per_km"]
    return tmp[cols]


def taskB_polars(pldf: pl.DataFrame, zones: pl.DataFrame) -> pl.DataFrame:
    tmp = (
        pldf.with_columns(
            fare_per_km=pl.col("fare_amount") / pl.col("trip_distance")
        ).join(zones, left_on="PULocationID", right_on="LocationID", how="left")
        .select(["tpep_pickup_datetime", "PULocationID", "Zone", "fare_per_km"])
    )
    return tmp


def taskC_pandas(pdf: pd.DataFrame) -> pd.DataFrame:
    g = pdf.groupby("passenger_count")
    z = (pdf["fare_amount"] - g["fare_amount"].transform("mean")) / g["fare_amount"].transform("std")
    out = pdf[["passenger_count", "fare_amount"]].copy()
    out["z"] = z
    return out


def taskC_polars(pldf: pl.DataFrame) -> pl.DataFrame:
    out = pldf.select([
        pl.col("passenger_count"),
        pl.col("fare_amount"),
        ((pl.col("fare_amount") - pl.mean("fare_amount").over("passenger_count")) /
         pl.std("fare_amount").over("passenger_count")).alias("z")
    ])
    return out


# Функция для бенчмаркинга
def bench_timer(fn: Callable[[], Any], repeat: int = 3, number: int = 1) -> Dict[str, Any]:
    times = timeit.repeat(fn, repeat=repeat, number=number)
    return {
        "n": repeat,
        "min_s": min(times),
        "median_s": stats.median(times),
        "mean_s": stats.mean(times),
        "max_s": max(times)
    }


# Функция для записи результатов
def record_bench(name: str, lib: str, stats_dict: Dict[str, Any], shape: Tuple[int, int]):
    row = {
        "task": name,
        "lib": lib,
        "n_runs": stats_dict["n"],
        "t_min_s": stats_dict["min_s"],
        "t_med_s": stats_dict["median_s"],
        "t_mean_s": stats_dict["mean_s"],
        "t_max_s": stats_dict["max_s"],
        "out_rows": shape[0],
        "out_cols": shape[1]
    }
    return row


# Функции-обертки для бенчмаркинга
def bm_taskA_pandas():
    taskA_pandas(taxi_pd)


def bm_taskA_polars_eager():
    taskA_polars_eager(taxi_pl)


def bm_taskA_polars_lazy_one():
    taskA_polars_lazy_scan(NYC_ONE)


def bm_taskB_pandas():
    taskB_pandas(taxi_pd, zones_pd)


def bm_taskB_polars():
    taskB_polars(taxi_pl, zones_pl)


def bm_taskC_pandas():
    taskC_pandas(taxi_pd)


def bm_taskC_polars():
    taskC_polars(taxi_pl)


# Основной код бенчмаркинга
bench_rows = []

print("=== Начало бенчмаркинга ===")

# WARM-UP
print("Прогрев функций...")
_ = taskA_pandas(taxi_pd)
_ = taskA_polars_eager(taxi_pl)
_ = taskA_polars_lazy_scan(NYC_ONE)
_ = taskB_pandas(taxi_pd, zones_pd)
_ = taskB_polars(taxi_pl, zones_pl)
_ = taskC_pandas(taxi_pd)
_ = taskC_polars(taxi_pl)
print("Прогрев завершен ✅")

# TASK A
print("\n=== Бенчмарк Task A (фильтрация + группировка) ===")
print("Измерение pandas...")
stats_pd = bench_timer(bm_taskA_pandas, repeat=3, number=1)
res_pd = taskA_pandas(taxi_pd)
bench_rows.append(record_bench("A_filter_group", "pandas", stats_pd, res_pd.shape))

print("Измерение polars eager...")
stats_pl_e = bench_timer(bm_taskA_polars_eager, repeat=3, number=1)
res_pl = taskA_polars_eager(taxi_pl)
bench_rows.append(record_bench("A_filter_group", "polars_eager", stats_pl_e, res_pl.shape))

print("Измерение polars lazy...")
stats_pl_l = bench_timer(bm_taskA_polars_lazy_one, repeat=3, number=1)
res_pl_lazy = taskA_polars_lazy_scan(NYC_ONE)
bench_rows.append(record_bench("A_filter_group", "polars_lazy", stats_pl_l, res_pl_lazy.shape))

print("TASK A завершен ✅")

# TASK B
print("\n=== Бенчмарк Task B (JOIN) ===")
print("Измерение pandas...")
stats_pd = bench_timer(bm_taskB_pandas, repeat=3, number=1)
res_pd = taskB_pandas(taxi_pd, zones_pd)
bench_rows.append(record_bench("B_join", "pandas", stats_pd, res_pd.shape))

print("Измерение polars eager...")
stats_pl_e = bench_timer(bm_taskB_polars, repeat=3, number=1)
res_pl = taskB_polars(taxi_pl, zones_pl)
bench_rows.append(record_bench("B_join", "polars_eager", stats_pl_e, res_pl.shape))

print("TASK B завершен ✅")

# TASK C
print("\n=== Бенчмарк Task C (Window операции) ===")
print("Измерение pandas...")
stats_pd = bench_timer(bm_taskC_pandas, repeat=3, number=1)
res_pd = taskC_pandas(taxi_pd)
bench_rows.append(record_bench("C_window", "pandas", stats_pd, res_pd.shape))

print("Измерение polars eager...")
stats_pl_e = bench_timer(bm_taskC_polars, repeat=3, number=1)
res_pl = taskC_polars(taxi_pl)
bench_rows.append(record_bench("C_window", "polars_eager", stats_pl_e, res_pl.shape))

print("TASK C завершен ✅")

# Создание итоговой таблицы результатов
bench_pd = pd.DataFrame(bench_rows)
bench_pd = bench_pd.sort_values(["task", "t_med_s"]).reset_index(drop=True)

print("\n=== Итоговые результаты бенчмаркинга ===")
print(bench_pd)

# Анализ результатов
print("\n=== Анализ результатов ===")
for task in bench_pd['task'].unique():
    task_data = bench_pd[bench_pd['task'] == task]
    fastest = task_data.loc[task_data['t_med_s'].idxmin()]
    slowest = task_data.loc[task_data['t_med_s'].idxmax()]

    speedup = slowest['t_med_s'] / fastest['t_med_s']
    print(f"\n{task}:")
    print(f"  Самый быстрый: {fastest['lib']} ({fastest['t_med_s']:.4f} сек)")
    print(f"  Самый медленный: {slowest['lib']} ({slowest['t_med_s']:.4f} сек)")
    print(f"  Ускорение: {speedup:.2f}x")

print("\n=== Бенчмаркинг завершен ===")
