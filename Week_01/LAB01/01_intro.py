# %% [markdown]
# # Неделя 1 — Вводный ноутбук
# Цели:
# - Проверка окружения (Python 3.11+, Jupyter kernel)
# - Загрузка и первичный обзор данных (Kaggle Titanic или альтернативный источник)
# - Быстрый EDA в pandas/polars
# - Первая интерактивная визуализация (Plotly/Altair)
# - Мини-пайплайн в scikit-learn и кросс-валидация

# %% [markdown]
# ## 0. Подготовка окружения
# Рекомендуемые зависимости (сохраните в `requirements.txt` и установите `pip install -r requirements.txt`):
#
# pandas>=2.2
# pyarrow>=16.0
# polars>=1.0
# plotly>=5.22
# altair>=5.3
# scikit-learn>=1.5
# joblib>=1.4
#
# Если используете conda: создайте `environment.yml`.

# %% [markdown]
# ## 1. Импорт библиотек

# %%
import sys, platform
print("Python:", sys.version)
print("Platform:", platform.platform())

import os
import pandas as pd
import polars as pl
import numpy as np

import plotly.express as px
import altair as alt

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score

# %% [markdown]
# ## 2. Загрузка данных
# **Вариант A (рекомендовано на занятии): Kaggle Titanic**
# - Скачайте `train.csv` из соревнования Kaggle "Titanic: Machine Learning from Disaster".
# - Поместите в `data/titanic.csv`.
#
# **Вариант B (быстрый старт без скачивания): seaborn**
# - Если установлен `seaborn`, можно загрузить встроенный датасет.
# - Этот вариант демонстрационный; предпочтительнее A для практики работы с файлами.

# %%
# Попытка загрузить локальный файл (вариант A)
csv_path = "data/titanic.csv"
if os.path.exists(csv_path):
    df = pd.read_csv(csv_path)
    source = "Kaggle local CSV"
else:
    # Fallback: seaborn встроенный датасет
    try:
        import seaborn as sns
        df = sns.load_dataset("titanic")
        source = "seaborn builtin"
    except Exception as e:
        raise RuntimeError(
            "Не удалось найти data/titanic.csv и загрузить seaborn датасет. "
            "Пожалуйста, скачайте Titanic (train.csv) и сохраните как data/titanic.csv."
        )
print("Источник данных:", source)
df.head()

# %% [markdown]
# ## 3. Приведение схемы (общее имя целевой переменной)
# В некоторых версиях Titanic целевая колонка называется `Survived` (0/1),
# в seaborn — `survived`. Приведём к единому имени `Survived`.

# %%
if "Survived" not in df.columns and "survived" in df.columns:
    df = df.rename(columns={"survived": "Survived"})
if "Pclass" not in df.columns and "pclass" in df.columns:
    df = df.rename(columns={"pclass": "Pclass"})
if "Sex" not in df.columns and "sex" in df.columns:
    df = df.rename(columns={"sex": "Sex"})
if "Age" not in df.columns and "age" in df.columns:
    df = df.rename(columns={"age": "Age"})
if "Fare" not in df.columns and "fare" in df.columns:
    df = df.rename(columns={"fare": "Fare"})
if "Embarked" not in df.columns and "embarked" in df.columns:
    df = df.rename(columns={"embarked": "Embarked"})

print(df.columns.tolist())

# %% [markdown]
# ## 4. Быстрый EDA (pandas)
# Посмотрим типы и простую статистику.

# %%
df.info()

# %%
df.describe(numeric_only=True)

# %%
df["Sex"].value_counts(dropna=False)

# %% [markdown]
# ## 5. Быстрый EDA (polars)
# Преобразуем в Polars и посчитаем пропуски.

# %%
pl_df = pl.from_pandas(df)
pl_df.select(pl.all().is_null().sum()).to_pandas()

# %% [markdown]
# ## 6. Первая визуализация
# Гистограмма возраста с разбиением по выживаемости (Plotly и Altair).

# %%
fig = px.histogram(df, x="Age", color="Survived", nbins=30, barmode="overlay", title="Распределение возраста по классам выживаемости")
fig.show()

# %%
alt.Chart(df).mark_bar().encode(
    x=alt.X("Age:Q", bin=alt.Bin(maxbins=30), title="Age"),
    y=alt.Y("count()", title="Count"),
    color=alt.Color("Survived:N")
).properties(title="Age distribution by survival (Altair)")

# %% [markdown]
# ## 7. Мини-pipeline (подготовка + логистическая регрессия)
# Выберем базовые числовые/категориальные признаки и оценим точность по CV.

# %%
target = "Survived"
features_num = [c for c in ["Age","Fare"] if c in df.columns]
features_cat = [c for c in ["Sex","Pclass","Embarked"] if c in df.columns]
features = features_num + features_cat

X = df[features]
y = df[target].astype(int)

pre = ColumnTransformer([
    ("num", SimpleImputer(strategy="median"), features_num),
    ("cat", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("oh", OneHotEncoder(handle_unknown="ignore"))
    ]), features_cat)
])

pipe = Pipeline([
    ("prep", pre),
    ("clf", LogisticRegression(max_iter=1000))
])

scores = cross_val_score(pipe, X, y, cv=5, scoring="accuracy")
print("CV accuracy: mean=%.3f ± %.3f" % (scores.mean(), scores.std()))

# %% [markdown]
# ## 8. (Опционально) Сохранение обученного пайплайна
# В реальном проекте сохраняем артефакт модели.

# %%
from joblib import dump
pipe.fit(X, y)
os.makedirs("reports", exist_ok=True)
dump(pipe, "reports/titanic_pipeline.joblib")
print("Saved to reports/titanic_pipeline.joblib")

# %% [markdown]
# ## 9. Мини-пример World Bank Open Data
# Демонстрация: загрузка индикатора (например, GDP per capita) и простой график.
# Установите библиотеку `wbdata` или используйте готовый CSV.
# Ниже — пример через pandas, если у вас есть заранее скачанный CSV:
#
# Источник: World Bank Open Data (укажите ссылку в README).
#
# Сохраните файл `data/wb_gdp_lux_deu.csv` со столбцами: `country,year,gdp_per_capita`.

# %%
wb_path = "data/wb_gdp_lux_deu.csv"
if os.path.exists(wb_path):
    wb = pd.read_csv(wb_path)
    wb = wb.query("country in ['LUX','DEU'] & year >= 1995")
    alt.Chart(wb).mark_line().encode(
        x="year:O",
        y="gdp_per_capita:Q",
        color="country:N"
    ).properties(title="GDP per capita (LUX vs DEU)")
else:
    print("Добавьте файл data/wb_gdp_lux_deu.csv или настройте wbdata для онлайн-загрузки.")

# %% [markdown]
# ## 10. Git: первый коммит (в Терминале VS Code)
# ```
# git init
# git add .
# git commit -m "Week 1: scaffold + EDA + pipeline + README"
# ```
# Не забудьте `.gitignore` и описание шагов воспроизводимости в `README.md`.
