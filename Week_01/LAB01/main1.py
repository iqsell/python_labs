## 📊 Упражнение 2 — Визуализация *(35%)*

import pandas as pd
import os

try:
    df
except NameError:
    csv_path = "data/titanic.csv"
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
    else:
        import seaborn as sns

        df = sns.load_dataset("titanic")

    # Приведение названий столбцов
    rename_map = {
        "survived": "Survived",
        "pclass": "Pclass",
        "sex": "Sex",
        "age": "Age",
        "fare": "Fare",
        "embarked": "Embarked",
    }
    df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})

print("ВАРИАНТ B - Altair-график")
print("=" * 50)

# Вариант B — Altair-график: доля выживших по Pclass и Sex
try:
    import altair as alt

    if {"Survived", "Pclass", "Sex"}.issubset(df.columns):
        # Сначала считаем агрегат с помощью pandas groupby
        survival_stats = df.groupby(['Pclass', 'Sex'])['Survived'].agg(
            count='count',
            survived_sum='sum',
            survival_rate='mean'
        ).reset_index()

        print("Статистика выживаемости по классам и полу:")
        print(survival_stats)

        # Создаем столбчатую диаграмму с Altair
        chart = alt.Chart(survival_stats).mark_bar().encode(
            x=alt.X('Pclass:O', title='Класс билета', axis=alt.Axis(labelAngle=0)),
            y=alt.Y('survival_rate:Q', title='Доля выживших', axis=alt.Axis(format='.0%')),
            color=alt.Color('Sex:N', title='Пол'),
            column=alt.Column('Sex:N', title='Пол'),
            tooltip=['Pclass', 'Sex', 'count', 'survived_sum', alt.Tooltip('survival_rate:Q', format='.1%')]
        ).properties(
            title='Доля выживших пассажиров по классу обслуживания и полу',
            width=200,
            height=300
        )

        chart.display()

    else:
        print("Для варианта B требуются столбцы Survived, Pclass и Sex.")

except ImportError:
    print("Altair не установлен. Установите: pip install altair")