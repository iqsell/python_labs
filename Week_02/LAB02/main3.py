
import pandas as pd
import os
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score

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

# 1) Определение признаков и целевой переменной
target = "Survived"
features_num = [c for c in ["Age", "Fare"] if c in df.columns]
features_cat = [c for c in ["Sex", "Pclass", "Embarked"] if c in df.columns]
features = features_num + features_cat

X = df[features].copy()
y = df[target].astype(int) if target in df.columns else None

if y is None or X.empty:
    raise ValueError("Нет целевой переменной или признаков для обучения пайплайна.")

print("Признаки для обучения:")
print(f"Числовые: {features_num}")
print(f"Категориальные: {features_cat}")
print(f"Размерность X: {X.shape}")
print(f"Целевая переменная: {y.name}")

# Проверка пропусков
print("\nПропуски в признаках:")
print(X.isnull().sum())

# 2) Построение Pipeline
preprocessor = ColumnTransformer([
    ("num", SimpleImputer(strategy="median"), features_num),
    ("cat", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ]), features_cat)
])

pipe = Pipeline([
    ("prep", preprocessor),
    ("clf", LogisticRegression(max_iter=1000, random_state=42))
])

print("\nСтруктура пайплайна:")
print(pipe)

# 3) Оценка точности с кросс-валидацией
print("\nЗапуск кросс-валидации...")
scores = cross_val_score(pipe, X, y, cv=5, scoring="accuracy")
print(f"Результаты кросс-валидации (5 folds):")
for i, score in enumerate(scores, 1):
    print(f"Fold {i}: {score:.3f}")

# 4) Вывод среднего и стандартного отклонения
mean_score = scores.mean()
std_score = scores.std()
print(f"\nТочность CV: {mean_score:.3f} ± {std_score:.3f}")
print(f"Или: {mean_score:.1%} ± {std_score:.1%}")

# Дополнительная информация о модели
print(f"\nЛучший результат: {scores.max():.3f}")
print(f"Худший результат: {scores.min():.3f}")

# Опционально: обучить на всех данных и сохранить модель
try:
    from joblib import dump
    import os

    # Обучаем на всех данных
    print("\nОбучение финальной модели на всех данных...")
    pipe.fit(X, y)

    # Создаем директорию если нет
    os.makedirs("reports", exist_ok=True)

    # Сохраняем модель
    dump(pipe, "reports/titanic_pipeline.joblib")
    print("Модель успешно сохранена в 'reports/titanic_pipeline.joblib'")

    # Проверка предсказаний на первых 5 примерах
    print("\nПредсказания для первых 5 пассажиров:")
    predictions = pipe.predict(X.head())
    probabilities = pipe.predict_proba(X.head())[:, 1]
    for i, (pred, prob) in enumerate(zip(predictions, probabilities)):
        actual = y.iloc[i]
        status = "✓" if pred == actual else "✗"
        print(f"Пассажир {i + 1}: предсказано {pred} (вероятность: {prob:.3f}), фактически {actual} {status}")

except Exception as e:
    print(f"\nСохранение модели пропущено: {e}")