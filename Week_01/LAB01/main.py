## 🧪 Упражнение 1 — Загрузка данных и первый обзор *(35%)*

import pandas as pd
import os

# 1) Загрузка данных
csv_path = "data/titanic.csv"
if os.path.exists(csv_path):
    df = pd.read_csv(csv_path)
    source = "Kaggle (локальный CSV)"
else:
    try:
        import seaborn as sns
        df = sns.load_dataset("titanic")
        source = "seaborn (встроенный)"
    except Exception as e:
        raise RuntimeError("Нет data/titanic.csv и не удалось загрузить seaborn.titanic. Установите seaborn или добавьте CSV.")
print("Источник данных:", source)

# 2) Приведение названий столбцов к единому виду
rename_map = {
    "survived": "Survived",
    "pclass": "Pclass",
    "sex": "Sex",
    "age": "Age",
    "fare": "Fare",
    "embarked": "Embarked",
}
df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})

# 3) Вывод информации о данных
print("\n" + "="*50)
print("DataFrame Info:")
print("="*50)
df.info()

print("\n" + "="*50)
print("Numeric Columns Description:")
print("="*50)
print(df.describe(numeric_only=True))

print("\n" + "="*50)
print("Пропуски по столбцам (отсортировано по убыванию):")
print("="*50)
na_table = df.isna().sum().sort_values(ascending=False).to_frame("Количество NaN")
print(na_table)

# Дополнительно: процент пропусков
print("\n" + "="*50)
print("Процент пропусков по столбцам:")
print("="*50)
missing_percent = (df.isna().sum() / len(df) * 100).sort_values(ascending=False)
missing_percent = missing_percent[missing_percent > 0]  # Только столбцы с пропусками
print(missing_percent.round(2))