# LAB02 — IO, nullable dtypes, индексация и merge

## Данные
Папка: `data/raw/`.
- `worldbank_gdp_pcap.csv` — GDP per capita (World Bank).
- `eurostat_population.csv` — Population total (World Bank, переименован для совместимости).
- `rus_regions_sample.csv` — небольшой региональный CSV (опционально). Если его нет — ноутбук сгенерирует заглушку.

Вы можете **автоматически скачать** первые два файла прямо из ноутбука (раздел 4.1).

## Шаги в ноутбуке
1) Чтение CSV/Excel (`engine="pyarrow"`, `dtype_backend="pyarrow"`).
2) Приведение типов к `Int64` / `Float64` / `string`.
3) Индексация `.loc/.iloc`, безопасные присваивания.
4) `merge` (GDP ⟷ population); примеры `concat` и `join`.
5) Экспорт в Parquet → `data/processed/gdp_population.parquet`.

## Запуск
```bash
pip install -r requirements.txt
jupyter lab  # или vscode
