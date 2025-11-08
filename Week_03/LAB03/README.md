# LAB03 — Polars, Arrow и бенчмаркинг vs pandas

## Данные
Папка `data/raw/`:
- `nyc_taxi_2022.parquet` или партиции `nyc_taxi_2022_*.parquet`
- `openml_medium.parquet`
- `taxi_zones.parquet`

> Если файлов нет, ноутбук сгенерирует синтетические аналоги автоматически.

## Что есть в ноутбуке
- Эквиваленты pandas ↔ polars (eager/lazy).
- JOIN и окно (z-score).
- Бенчмарк времени: повторы, warm-up, разделение IO/compute.
- Межоперабельность: pandas ↔ Arrow ↔ Polars (Parquet/Feather).
- (Опционально) DuckDB сравнение.

## Выходные артефакты
- `data/processed/bench_all.csv`
- `reports/bench_median_time.png`
- `data/processed/openml_ratio_mean.parquet` / `.feather`
- `reports/README_LAB03.md` (формируется ноутбуком)
- `requirements_min.txt` (формируется ноутбуком)

## Запуск
```bash
pip install -r requirements.txt
jupyter lab   # или VS Code
