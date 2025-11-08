
# Лабораторная 3 — Polars, Arrow и бенчмаркинг vs pandas

## Данные
- NYC Taxi (партиции или единый Parquet) — `data/raw/nyc_taxi_2022*.parquet`
- OpenML-подобный набор — `data/raw/openml_medium.parquet`
- Справочник зон — `data/raw/taxi_zones.parquet`

При отсутствии файлов ноутбук создаёт синтетику, сохраняет её в `data/raw/`.

## Методика бенчмарка
- Эквивалентные трансформации в pandas / polars (eager / lazy `scan_parquet`).
- Повторы (`repeat`) через `timeit.repeat`, warm-up вне замера.
- Разделение IO и compute (где возможно), фиксация типов и ключей для корректных JOIN.
- Проверка эквивалентности результатов (допуск малых численных расхождений).

## Версии окружения
- Python: 3.14.0
- pandas: 2.3.3
- polars: 1.34.0
- pyarrow: 22.0.0

## Артефакты
- Сводный бенчмарк: `data/processed/bench_all.csv`
- График медианного времени: `reports/bench_median_time.png`
- Отдельные результаты OpenML: `data/processed/openml_ratio_mean.parquet` / `.feather`

## Ключевые наблюдения
- Lazy `scan_parquet` часто выигрывает на множестве файлов благодаря predicate/project pushdown.
- Строгие типы (Arrow) и согласованные ключи уменьшают сюрпризы при JOIN.
- В окнах (window) Polars обычно быстрее за счёт эффективной реализации агрегаций.

## Повторяемость
- Используйте те же версии библиотек.
- Объём данных влияет на абсолютные времена; сравнивайте **относительно** (коэффициенты).
