from train import prepare_data, NUMERIC_COLS, CATEGORY_COLS


def test_prepare_data(split_data):
    """Проверка разделения данных на train и test."""

    X_train, X_test, y_train, y_test = split_data

    # Проверяем размеры выборок
    assert X_train.shape == (8, 10)
    assert X_test.shape == (2, 10)

    # Проверяем соответствие признаков и целевой переменной
    assert len(X_train) == len(y_train)
    assert len(X_test) == len(y_test)

    # Проверяем состав признаков
    assert list(X_train.columns) == NUMERIC_COLS + CATEGORY_COLS
    assert list(X_test.columns) == NUMERIC_COLS + CATEGORY_COLS

    # Проверяем отсутствие пересечений выборок
    assert set(X_train.index).isdisjoint(X_test.index)


def test_remove_invalid_prices(sample_data):
    """Проверка исключения нулевых и отрицательных цен."""

    df = sample_data.copy()

    df.loc[0, "price"] = 0
    df.loc[1, "price"] = -100

    X_train, X_test, y_train, y_test = prepare_data(df)

    assert len(X_train) + len(X_test) == 8
    assert (y_train > 0).all()