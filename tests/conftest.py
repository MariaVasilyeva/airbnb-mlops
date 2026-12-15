import pandas as pd
import pytest

from train import prepare_data, build_pipeline


@pytest.fixture
def sample_data():
    """Небольшой набор данных для тестирования."""

    return pd.DataFrame({
        "latitude": [51.43, 51.51, 51.54, 51.48, 51.52,
                     51.49, 51.50, 51.53, 51.45, 51.46],

        "longitude": [-0.16, -0.14, 0.12, -0.10, -0.15,
                      -0.11, -0.13, -0.09, -0.18, -0.12],

        "accommodates": [2, 5, 4, 2, 3, 6, 2, 4, 3, 5],
        "bathrooms": [1, 1, 2, 1, 1, 2, 1, 2, 1, 2],
        "bedrooms": [1, 3, 2, 1, 2, 3, 1, 2, 1, 3],
        "beds": [1, 3, 2, 1, 2, 4, 1, 2, 2, 3],
        "minimum_nights": [1, 2, 2, 1, 3, 2, 1, 2, 3, 1],

        "neighbourhood_cleansed": [
            "Wandsworth", "Westminster", "Camden", "Camden",
            "Westminster", "Wandsworth", "Camden",
            "Westminster", "Wandsworth", "Camden",
        ],

        "property_type": [
            "Entire condo", "Entire rental unit",
            "Entire condo", "Entire rental unit",
            "Entire condo", "Entire rental unit",
            "Entire condo", "Entire rental unit",
            "Entire condo", "Entire rental unit",
        ],

        "room_type": [
            "Entire home/apt", "Private room",
            "Entire home/apt", "Private room",
            "Entire home/apt", "Private room",
            "Entire home/apt", "Private room",
            "Entire home/apt", "Private room",
        ],

        "price": [130, 232, 216, 110, 150, 300, 120, 240, 140, 250],
    })


@pytest.fixture
def split_data(sample_data):
    """Разделение данных на train и test."""

    return prepare_data(sample_data)


@pytest.fixture
def trained_model(split_data):
    """Обученный Pipeline для тестирования."""

    X_train, X_test, y_train, y_test = split_data

    pipeline = build_pipeline(
        n_estimators=5,
        min_samples_leaf=1,
    )

    pipeline.fit(X_train, y_train)

    return pipeline