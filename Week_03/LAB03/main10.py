import pandas as pd
import polars as pl
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from pathlib import Path

# Создание директорий
LAB_ROOT = Path.cwd().resolve()
PROC = LAB_ROOT / "data" / "processed"
PROC.mkdir(parents=True, exist_ok=True)

print("=== Создание тестовых данных для межоперабельности ===")


# Создание синтетических OpenML-подобных данных
def create_openml_synth(n: int = 10000, seed: int = 123) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "country": rng.choice(["DE", "FR", "US", "GB", "RU", "ES"], size=n),
        "year": rng.integers(2000, 2024, size=n),
        "feat1": rng.normal(0, 1, size=n),
        "feat2": rng.exponential(1.0, size=n),
        "target": rng.normal(10, 3, size=n)
    })
    return df


# Создание данных
openml_pd = create_openml_synth(n=10000)
print(f"Созданы тестовые данные: {openml_pd.shape}")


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


# OpenML задача для демонстрации межоперабельности
def om_task_pandas(df: pd.DataFrame) -> pd.DataFrame:
    print("Выполнение OpenML задачи в pandas...")
    res = (
        df.loc[df["year"] >= 2010]
        .assign(ratio=lambda d: d["feat1"] / (1.0 + d["feat2"]))
        .groupby(["country", "year"], as_index=False)
        .agg(ratio_mean=("ratio", "mean"))
        .sort_values(["country", "year"])
    )
    return res


def om_task_polars(df: pl.DataFrame) -> pl.DataFrame:
    print("Выполнение OpenML задачи в polars...")
    res = (
        df.filter(pl.col("year") >= 2010)
        .with_columns(ratio=pl.col("feat1") / (1.0 + pl.col("feat2")))
        .group_by(["country", "year"]).agg(pl.mean("ratio").alias("ratio_mean"))
        .sort(["country", "year"])
    )
    return res


print("=== Выполнение OpenML задачи ===")
openml_pl = pl.from_pandas(openml_pd)

om_pd = om_task_pandas(openml_pd)
om_pl = om_task_polars(openml_pl)

print("OpenML задача выполнена:")
quick_info_pandas(om_pd, "openml pandas")
quick_info_polars(om_pl, "openml polars")

# Проверка эквивалентности
print("Проверка эквивалентности результатов...")
assert_equivalent_tables(om_pd, om_pl, sort_by=["country", "year"])
print("Эквивалентность OpenML задачи OK ✅")

# Демонстрация межоперабельности Arrow
print("\n" + "=" * 50)
print("ДЕМОНСТРАЦИЯ МЕЖОПЕРАБЕЛЬНОСТИ ARROW")
print("=" * 50)

print("\n=== Шаг 1: Pandas → Arrow ===")
print("Конвертация pandas DataFrame в Arrow Table...")
tbl = pa.Table.from_pandas(om_pd)
print(f"Arrow Table создан: {tbl.shape}")
print(f"Схема Arrow Table:")
print(tbl.schema)

print("\n=== Шаг 2: Arrow → Polars ===")
print("Конвертация Arrow Table в Polars DataFrame...")
om_pl_from_arrow = pl.from_arrow(tbl)
print(f"Polars DataFrame создан: {om_pl_from_arrow.shape}")
quick_info_polars(om_pl_from_arrow, "polars from arrow")

print("\n=== Шаг 3: Polars → Pandas (с Arrow типами) ===")
print("Конвертация Polars DataFrame обратно в pandas с Arrow типами...")
om_pd_back = om_pl_from_arrow.to_pandas(use_pyarrow_extension_array=True)
print(f"Pandas DataFrame создан: {om_pd_back.shape}")
quick_info_pandas(om_pd_back, "pandas from polars (arrow)")

print("\n=== Проверка целостности данных ===")
print("Проверка Pandas → Arrow → Polars...")
assert_equivalent_tables(om_pd, om_pl_from_arrow)
print("✅ Pandas → Arrow → Polars: OK")

print("Проверка Pandas → Arrow → Polars → Pandas...")
assert_equivalent_tables(om_pd, om_pd_back)
print("✅ Pandas → Arrow → Polars → Pandas: OK")

# Анализ преимуществ межоперабельности
print("\n" + "=" * 50)
print("ПРЕИМУЩЕСТВА МЕЖОПЕРАБЕЛЬНОСТИ ARROW")
print("=" * 50)

print("1. 🔄 Единый формат в памяти")
print("   - Данные остаются в Arrow формате при конвертациях")
print("   - Минимизация копирования данных")

print("\n2. 🚀 Высокая производительность")
print("   - Нулевая сериализация между библиотеками")
print("   - Эффективное использование памяти")

print("\n3. 📊 Совместимость типов")
print("   - Единая система типов между pandas, Polars и Arrow")
print("   - Поддержка сложных типов (временные ряды, геоданные)")

print("\n4. 🌐 Межъязыковая совместимость")
print("   - Совместимость с R, Julia, Spark через Arrow")
print("   - Единый формат для распределенных систем")

# Сохранение в разных форматах
print("\n" + "=" * 50)
print("СОХРАНЕНИЕ В РАЗЛИЧНЫХ ФОРМАТАХ")
print("=" * 50)

# Сохранение в Parquet
parq_out = PROC / "openml_ratio_mean.parquet"
print(f"Сохранение в Parquet: {parq_out}")
try:
    # Современный способ (для новых версий PyArrow)
    tbl.write_parquet(parq_out)
    print("✅ Parquet сохранен (современный метод)")
except AttributeError:
    # Совместимый способ (для старых версий PyArrow)
    pq.write_table(tbl, parq_out)
    print("✅ Parquet сохранен (совместимый метод)")

# Сохранение в Arrow IPC (Feather) - исправленная версия
ipc_out = PROC / "openml_ratio_mean.feather"
print(f"Сохранение в Arrow IPC (Feather): {ipc_out}")
try:
    # Попробуем разные методы записи Feather
    try:
        # Способ 1: Современный метод
        tbl.write_feather(ipc_out)
        print("✅ Arrow IPC сохранен (современный метод)")
    except AttributeError:
        try:
            # Способ 2: Через pyarrow.feather
            import pyarrow.feather as feather

            feather.write_feather(tbl, ipc_out)
            print("✅ Arrow IPC сохранен (через pyarrow.feather)")
        except ImportError:
            # Способ 3: Альтернатива через pandas
            om_pd.to_feather(ipc_out)
            print("✅ Arrow IPC сохранен (через pandas)")
except Exception as e:
    print(f"⚠️ Не удалось сохранить в Feather: {e}")
    print("Пропускаем сохранение в Feather формате")

# Сохранение в CSV для сравнения
csv_out = PROC / "openml_ratio_mean.csv"
print(f"Сохранение в CSV: {csv_out}")
om_pd.to_csv(csv_out, index=False)
print("✅ CSV сохранен")

# Сравнение размеров файлов
print("\n=== Сравнение размеров файлов ===")
file_sizes = {}
for file_path in [parq_out, ipc_out, csv_out]:
    if file_path.exists():
        size_mb = file_path.stat().st_size / (1024 * 1024)
        file_sizes[file_path.suffix] = size_mb
        print(f"  {file_path.name}: {size_mb:.2f} MB")

if file_sizes:
    smallest_format = min(file_sizes, key=file_sizes.get)
    largest_format = max(file_sizes, key=file_sizes.get)
    compression_ratio = file_sizes[largest_format] / file_sizes[smallest_format]
    print(f"\n📊 Сравнение размеров:")
    print(f"   Самый эффективный: {smallest_format} ({file_sizes[smallest_format]:.2f} MB)")
    print(f"   Наименее эффективный: {largest_format} ({file_sizes[largest_format]:.2f} MB)")
    if len(file_sizes) > 1:
        print(f"   Коэффициент сжатия: {compression_ratio:.1f}x")

# Демонстрация работы с разными типами данных
print("\n" + "=" * 50)
print("РАБОТА С РАЗНЫМИ ТИПАМИ ДАННЫХ")
print("=" * 50)

# Создание данных со сложными типами
complex_data_pd = pd.DataFrame({
    "strings": ["apple", "banana", "cherry"] * 100,
    "integers": np.arange(300),
    "floats": np.random.normal(0, 1, 300),
    "booleans": np.random.choice([True, False], 300),
    "categories": pd.Categorical(["A", "B", "C"] * 100),
    "timestamps": pd.date_range("2023-01-01", periods=300, freq="H")
})

print("Созданы данные со сложными типами:")
quick_info_pandas(complex_data_pd, "complex data pandas")

# Конвертация через Arrow
complex_arrow = pa.Table.from_pandas(complex_data_pd)
complex_pl = pl.from_arrow(complex_arrow)

print("Данные конвертированы через Arrow:")
quick_info_polars(complex_pl, "complex data polars (via arrow)")

print("\n=== Проверка сохранения типов ===")
print("Исходные типы (pandas):")
for col, dtype in complex_data_pd.dtypes.items():
    print(f"  {col}: {dtype}")

print("\nТипы после Arrow → Polars:")
for col, dtype in complex_pl.schema.items():
    print(f"  {col}: {dtype}")

# Проверка чтения сохраненных файлов
print("\n" + "=" * 50)
print("ПРОВЕРКА ЧТЕНИЯ СОХРАНЕННЫХ ФАЙЛОВ")
print("=" * 50)

# Чтение Parquet файла
print("Чтение Parquet файла...")
try:
    parquet_read = pq.read_table(parq_out)
    print(f"✅ Parquet прочитан: {parquet_read.shape}")

    # Конвертация обратно в Polars для проверки
    parquet_pl = pl.from_arrow(parquet_read)
    print(f"✅ Parquet → Polars: {parquet_pl.shape}")
except Exception as e:
    print(f"❌ Ошибка чтения Parquet: {e}")

# Чтение CSV файла
print("Чтение CSV файла...")
try:
    csv_read = pd.read_csv(csv_out)
    print(f"✅ CSV прочитан: {csv_read.shape}")

    # Конвертация в Polars для проверки
    csv_pl = pl.from_pandas(csv_read)
    print(f"✅ CSV → Polars: {csv_pl.shape}")
except Exception as e:
    print(f"❌ Ошибка чтения CSV: {e}")

# Дополнительная демонстрация: производительность конвертаций
print("\n" + "=" * 50)
print("ДЕМОНСТРАЦИЯ ПРОИЗВОДИТЕЛЬНОСТИ")
print("=" * 50)

import time


# Измерение времени конвертации
def measure_conversion_time(func, *args):
    start_time = time.time()
    result = func(*args)
    end_time = time.time()
    return result, end_time - start_time


print("Измерение времени конвертаций:")
print("Pandas → Arrow...")
_, time_pd_to_arrow = measure_conversion_time(pa.Table.from_pandas, om_pd)
print(f"  Время: {time_pd_to_arrow:.4f} сек")

print("Arrow → Polars...")
_, time_arrow_to_pl = measure_conversion_time(pl.from_arrow, tbl)
print(f"  Время: {time_arrow_to_pl:.4f} сек")

print("Polars → Pandas...")
_, time_pl_to_pd = measure_conversion_time(om_pl.to_pandas)
print(f"  Время: {time_pl_to_pd:.4f} сек")

print("\nСуммарное время конвертаций:")
total_time = time_pd_to_arrow + time_arrow_to_pl + time_pl_to_pd
print(f"  Pandas → Arrow → Polars → Pandas: {total_time:.4f} сек")

print("\n" + "=" * 50)
print("УПРАЖНЕНИЕ 10 ЗАВЕРШЕНО УСПЕШНО! 🎉")
print("=" * 50)
