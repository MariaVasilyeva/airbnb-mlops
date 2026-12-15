import pickle
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

from data_io import read_s3_csv
from train import prepare_data


load_dotenv()

S3_BUCKET = "mlops26-course-bucket"
S3_KEY = "prepared/train.csv"

MODEL_PATH = Path("artifacts/model.pkl")
OUTPUT_DIR = Path("data/predictions")

RANDOM_STATE = 42


def main():

    # Загрузка исходных данных
    df = read_s3_csv(S3_BUCKET, S3_KEY)

    # Воспроизводим разделение данных из ДЗ1
    _, X_test, _, y_test = prepare_data(df)

    # Загрузка обученного Pipeline
    with MODEL_PATH.open("rb") as file:
        pipeline = pickle.load(file)

    # Получение предсказаний
    data = X_test.copy()
    data["price"] = y_test
    data["prediction"] = pipeline.predict(X_test)

    # Разделение объявлений по вместимости
    small = data[data["accommodates"] < 4]
    large = data[data["accommodates"] >= 4]

    # Базовая выборка
    baseline = pd.concat([
        small.sample(n=225, random_state=RANDOM_STATE),
        large.sample(n=175, random_state=RANDOM_STATE),
    ])

    # Исключаем уже использованные наблюдения
    remaining = data.drop(index=baseline.index)

    small_remaining = remaining[remaining["accommodates"] < 4]
    large_remaining = remaining[remaining["accommodates"] >= 4]

    # Новая выборка с увеличенной долей жилья для 4+ гостей
    current = pd.concat([
        small_remaining.sample(n=120, random_state=RANDOM_STATE),
        large_remaining.sample(n=280, random_state=RANDOM_STATE),
    ])

    # Проверка отсутствия пересечений
    assert set(baseline.index).isdisjoint(current.index)

    # Перемешивание строк
    baseline = baseline.sample(frac=1, random_state=RANDOM_STATE)
    current = current.sample(frac=1, random_state=RANDOM_STATE)

    # Выбор столбцов для дашборда
    columns = [
        "accommodates",
        "bedrooms",
        "room_type",
        "neighbourhood_cleansed",
        "prediction",
        "price",
    ]

    baseline = baseline[columns]
    current = current[columns]

    # Сохранение CSV
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    baseline.to_csv(
        OUTPUT_DIR / "baseline_predictions.csv",
        index=False,
    )

    current.to_csv(
        OUTPUT_DIR / "current_predictions.csv",
        index=False,
    )

    # Проверка результатов
    for name, sample in [
        ("Baseline", baseline),
        ("Current", current),
    ]:
        print(f"\n{name}")
        print("Размер выборки:", sample.shape)
        print(
            "Доля жилья для 4+ гостей:",
            f"{(sample['accommodates'] >= 4).mean():.2%}",
        )
        print(
            "Средняя прогнозируемая цена:",
            round(sample["prediction"].mean(), 2),
        )
        print(
            "Медианная прогнозируемая цена:",
            round(sample["prediction"].median(), 2),
        )


if __name__ == "__main__":
    main()