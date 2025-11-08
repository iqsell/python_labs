import pandas as pd
import polars as pl
import numpy as np
from pathlib import Path
from typing import Optional
import glob

NYC_GLOB = str(Path("data/raw/nyc_taxi_2022_*.parquet"))
NYC_ONE = Path("data/raw/nyc_taxi_2022.parquet")
OPENML_ONE = Path("data/raw/openml_medium.parquet")
ZONES_ONE = Path("data/raw/taxi_zones.parquet")

print("Пути к файлам:")
print("NYC_GLOB:", NYC_GLOB)
print("NYC_ONE:", NYC_ONE)
print("OPENML_ONE:", OPENML_ONE)
print("ZONES_ONE:", ZONES_ONE)


def try_read_parquet(path: Path) -> Optional[pd.DataFrame]:
    if path.exists():
        return pd.read_parquet(path, engine="pyarrow")
    return None


def glob_exists(glob_pattern: str) -> bool:
    return len(glob.glob(glob_pattern)) > 0


def create_taxi_synth(n: int = 100000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ts = pd.date_range("2022-01-01", periods=n, freq="min")
    df = pd.DataFrame({
        "tpep_pickup_datetime": ts,
        "PULocationID": rng.integers(1, 264, size=n),
        "passenger_count": rng.integers(1, 6, size=n),
        "trip_distance": rng.gamma(shape=2.0, scale=2.0, size=n).round(2),
        "fare_amount": rng.gamma(shape=5.0, scale=3.0, size=n).round(2),
        "tip_amount": rng.gamma(shape=2.0, scale=1.0, size=n).round(2),
    })
    return df


def create_zones_synth(m: int = 263) -> pd.DataFrame:
    df = pd.DataFrame({
        "LocationID": np.arange(1, m + 1, dtype=int),
        "Zone": [f"Zone_{i}" for i in range(1, m + 1)]
    })
    return df


def create_openml_synth(n: int = 300000, seed: int = 123) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "country": rng.choice(["DE", "FR", "US", "GB", "RU", "ES"], size=n),
        "year": rng.integers(2000, 2024, size=n),
        "feat1": rng.normal(0, 1, size=n),
        "feat2": rng.exponential(1.0, size=n),
        "target": rng.normal(10, 3, size=n)
    })
    return df


# Создаем директории если не существуют
NYC_ONE.parent.mkdir(parents=True, exist_ok=True)
ZONES_ONE.parent.mkdir(parents=True, exist_ok=True)
OPENML_ONE.parent.mkdir(parents=True, exist_ok=True)

# Загрузка или создание данных taxi
print("\n=== Загрузка данных taxi ===")
if glob_exists(NYC_GLOB):
    taxi_pd = None
    print("Найдены файлы по шаблону NYC_GLOB")
else:
    taxi_pd = try_read_parquet(NYC_ONE)
    if taxi_pd is not None:
        print("Найден файл NYC_ONE")

if taxi_pd is None:
    print("⚠️ NYC Taxi не найден — создаю синтетический набор (~100k строк)...")
    taxi_pd = create_taxi_synth(n=100000)
    taxi_pd.to_parquet(NYC_ONE, engine="pyarrow", index=False)
    print("✅ Сохранено:", NYC_ONE)
else:
    print("✅ NYC Taxi загружен из файла")

# Загрузка или создание данных zones
print("\n=== Загрузка данных zones ===")
zones_pd = try_read_parquet(ZONES_ONE)
if zones_pd is None:
    print("⚠️ Zones не найдены — создаю синтетические...")
    zones_pd = create_zones_synth()
    zones_pd.to_parquet(ZONES_ONE, engine="pyarrow", index=False)
    print("✅ Сохранено:", ZONES_ONE)
else:
    print("✅ Zones загружены из файла")

# Загрузка или создание данных openml
print("\n=== Загрузка данных openml ===")
openml_pd = try_read_parquet(OPENML_ONE)
if openml_pd is None:
    print("⚠️ OpenML набор не найден — создаю синтетический (~300k строк)...")
    openml_pd = create_openml_synth(n=300000)
    openml_pd.to_parquet(OPENML_ONE, engine="pyarrow", index=False)
    print("✅ Сохранено:", OPENML_ONE)
else:
    print("✅ OpenML данные загружены из файла")

print("\n=== Загрузка в Polars ===")
# Загрузка в Polars
taxi_pl = pl.read_parquet(NYC_ONE)
zones_pl = pl.read_parquet(ZONES_ONE)
openml_pl = pl.read_parquet(OPENML_ONE)

print("✅ Данные загружены в Polars")


# Функция для быстрого осмотра данных (если не определена ранее)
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


# Быстрый осмотр данных
print("\n=== Быстрый осмотр данных ===")
quick_info_pandas(taxi_pd, "taxi(pd)")
quick_info_pandas(zones_pd, "zones(pd)")
quick_info_pandas(openml_pd, "openml(pd)")

print("Все данные готовы ✅")
