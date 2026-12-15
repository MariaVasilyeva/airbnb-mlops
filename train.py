import os
import pickle
from pathlib import Path

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from data_io import read_s3_csv


NUMERIC_COLS = [
    "latitude", "longitude", "accommodates", "bathrooms",
    "bedrooms", "beds", "minimum_nights",
]

CATEGORY_COLS = [
    "neighbourhood_cleansed", "property_type", "room_type"
]

RANDOM_STATE = 42


def prepare_data(df):
    """Подготовка данных и разделение на train и test."""

    data = df.loc[df["price"] > 0]

    X = data[NUMERIC_COLS + CATEGORY_COLS]
    y = data["price"]

    return train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )


def build_pipeline(n_estimators=100, min_samples_leaf=3):
    """Создание Pipeline с заданными гиперпараметрами."""

    category_transformer = Pipeline([
        ("imputer", SimpleImputer(
            strategy="constant", fill_value="unknown"
        )),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])

    preprocessor = ColumnTransformer([
        ("numeric", SimpleImputer(strategy="median"), NUMERIC_COLS),
        ("category", category_transformer, CATEGORY_COLS),
    ])

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", RandomForestRegressor(
            n_estimators=n_estimators,
            min_samples_leaf=min_samples_leaf,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )),
    ])

    return pipeline


def evaluate_model(pipeline, X_test, y_test):
    """Расчёт метрик на тестовой выборке."""

    predictions = pipeline.predict(X_test)

    return {
        "MAE": mean_absolute_error(y_test, predictions),
        "RMSE": np.sqrt(mean_squared_error(y_test, predictions)),
    }


def main():
    """Обучение и сохранение модели."""

    bucket = os.environ["S3_BUCKET"]
    key = os.environ["S3_KEY"]
    model_path = Path("artifacts/model.pkl")

    df = read_s3_csv(bucket, key)

    X_train, X_test, y_train, y_test = prepare_data(df)

    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    metrics = evaluate_model(pipeline, X_test, y_test)

    print(f"Train: {len(X_train)}, test: {len(X_test)}")
    print(f"MAE: {metrics['MAE']:.2f}")
    print(f"RMSE: {metrics['RMSE']:.2f}")

    model_path.parent.mkdir(parents=True, exist_ok=True)

    with model_path.open("wb") as file:
        pickle.dump(pipeline, file)

    print(f"Модель сохранена: {model_path}")


if __name__ == "__main__":
    main()