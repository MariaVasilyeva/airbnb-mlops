import pickle

import pytest
from fastapi.testclient import TestClient

import api


def test_predict(trained_model, split_data, tmp_path, monkeypatch):
    """Проверка POST /predict без запуска Docker."""

    # Сохраняем тестовую модель
    model_path = tmp_path / "model.pkl"

    with model_path.open("wb") as file:
        pickle.dump(trained_model, file)

    # Подменяем путь к модели
    monkeypatch.setattr(api, "MODEL_PATH", model_path)

    # Подготавливаем данные одного объявления
    _, X_test, _, _ = split_data

    listing = X_test.iloc[[0]]
    payload = listing.to_dict(orient="records")[0]

    # Получаем ожидаемое предсказание
    expected = trained_model.predict(listing)[0]

    # Отправляем запрос через TestClient
    with TestClient(api.app) as client:
        response = client.post("/predict", json=payload)

    # Проверяем ответ API
    assert response.status_code == 200
    assert "prediction" in response.json()
    assert response.json()["prediction"] == pytest.approx(expected)