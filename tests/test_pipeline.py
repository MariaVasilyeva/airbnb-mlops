import pickle

import numpy as np


def test_pipeline_predictions(trained_model, split_data):
    """Проверка преобразований и количества предсказаний."""

    _, X_test, _, _ = split_data

    X_test = X_test.copy()

    # Добавляем пропущенное значение
    X_test.loc[X_test.index[0], "bathrooms"] = np.nan

    # Добавляем неизвестную категорию
    X_test.loc[X_test.index[1], "room_type"] = "Unknown room"

    predictions = trained_model.predict(X_test)

    assert len(predictions) == len(X_test)
    assert np.isfinite(predictions).all()


def test_pipeline_serialization(trained_model, split_data, tmp_path):
    """Проверка сохранения и загрузки Pipeline."""

    _, X_test, _, _ = split_data

    predictions_before = trained_model.predict(X_test)

    # Сохранение модели
    model_path = tmp_path / "model.pkl"

    with model_path.open("wb") as file:
        pickle.dump(trained_model, file)

    # Загрузка модели
    with model_path.open("rb") as file:
        loaded_model = pickle.load(file)

    predictions_after = loaded_model.predict(X_test)

    np.testing.assert_allclose(
        predictions_before,
        predictions_after,
    )