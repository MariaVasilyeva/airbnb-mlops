# Airbnb MLOps

Учебный проект по MLOps в ВШЭ на данных Inside Airbnb. Задача — предсказать цену за ночь по характеристикам и расположению жилья. В ноутбуке
`01_read_data.ipynb` данные загружаются из S3 в `pandas.DataFrame`.
При ошибке доступа или сети функция `read_data()` может прочитать локальную копию CSV.

## Источник данных

- Хранилище — Yandex Object Storage (S3-совместимое).
- Endpoint — `https://storage.yandexcloud.net`.
- Путь к данным — `s3://mlops26-course-bucket/prepared/train.csv`.
- Путь к локальной копии — `data/train.csv` относительно корня проекта.

## Окружение и зависимости

Рабочая среда — macOS, VS Code с поддержкой Jupyter Notebook и виртуальное
окружение Python `.venv`. Команды выполняются в терминале из корня репозитория.

При первом запуске создайте окружение:

```bash
python3 -m venv .venv
```

Активируйте его и установите зависимости:

```bash
source .venv/bin/activate
python -m pip install boto3 pandas numpy scikit-learn ipykernel notebook
```

## Доступ к S3

Для чтения данных нужны две переменные окружения:

- `AWS_ACCESS_KEY_ID` — идентификатор ключа доступа.
- `AWS_SECRET_ACCESS_KEY` — секретный ключ.

Если выданные ключи сохранены в локальном файле `secretkeys.py` под именами
`KEY_ID` и `ACCESS_KEY`, выполните в терминале:

```bash
export AWS_ACCESS_KEY_ID="$(python -c 'from secretkeys import KEY_ID; print(KEY_ID)')"
export AWS_SECRET_ACCESS_KEY="$(python -c 'from secretkeys import ACCESS_KEY; print(ACCESS_KEY)')"
```

Файл `secretkeys.py` и папка `data/` исключены из Git через `.gitignore`.

## Запуск и проверка

Из того же терминала запустите Jupyter, чтобы ядро получило переменные окружения:

```bash
python -m notebook 01_read_data.ipynb
```

Выполните ячейки сверху вниз. В ноутбуке проверяются два сценария:

1. **Чтение из S3.** Функция `read_s3_csv()` загружает `prepared/train.csv`.
   В выводе видны первые строки, размер таблицы и названия столбцов.
2. **Чтение локальной копии.** После сохранения данных в `data/train.csv`
   проверочная ячейка запрашивает заведомо отсутствующий ключ с суффиксом
   `.missing`. Функция `read_data()` сообщает о переходе к локальному файлу
   и возвращает таблицу из него.

### Обучение модели

`02_training.ipynb` читает CSV напрямую из S3 через общий модуль `data_io.py`. Ноутбук сравнивает случайный лес с прогнозом по медианной цене обучающей выборки. Для проверки качества отложены 20% объявлений (`random_state=42`).

### Воспроизводимый пайплайн

Чтобы обучить и сохранить модель с чистого ядра, запустите из терминала с настроенным доступом к S3:

```bash
python -m notebook 03_pipeline.ipynb
```

Выполните все ячейки сверху вниз. Ноутбук самостоятельно читает данные через `data_io.py`. Внутри `sklearn.pipeline.Pipeline` преобразователь `ColumnTransformer` заполняет пропуски в семи числовых признаках медианами. Для трёх категориальных признаков (район, тип жилья и тип комнаты) он заменяет пропуски на `unknown` и применяет `OneHotEncoder(handle_unknown="ignore")`. Медианы, словарь категорий и случайный лес обучаются только на тренировочной выборке.

| Результат проверки | Значение |
|---|---:|
| Объявлений в обучающей выборке | 4 579 |
| Объявлений в тестовой выборке | 1 145 |
| MAE на тесте | 98,61 |
| RMSE на тесте | 283,70 |

Ноутбук записывает обученный пайплайн в `model.pkl` в корне проекта с помощью `pickle.dump`. Затем он загружает файл через `pickle.load`, получает прогнозы на исходных признаках тестовой выборки и сравнивает их с прогнозами до сохранения. В контрольном запуске проверка `np.testing.assert_allclose` прошла для всех 1 145 объявлений.

## Обучение модели в Docker

Сервис `train` запускает `train.py`: читает данные из S3, обучает sklearn Pipeline,
вычисляет MAE и RMSE на тестовой выборке и сохраняет модель в именованный том
`model_artifacts`.

Запустите Docker и откройте терминал в корне репозитория. Задайте
`AWS_ACCESS_KEY_ID` и `AWS_SECRET_ACCESS_KEY` по инструкции из раздела
«Доступ к S3». В том же терминале укажите источник данных и запустите обучение:

```bash
export S3_BUCKET="mlops26-course-bucket"
export S3_KEY="prepared/train.csv"
docker compose up --build --exit-code-from train train
```

Compose передаёт параметры S3 контейнеру через переменные окружения.
При успешном запуске в логе появляется `train-1 exited with code 0`.

Чтобы проверить сохранённую модель из нового контейнера, выполните:

```bash
docker compose run --rm --no-deps train ls -lh /app/artifacts/model.pkl
```

В контрольном запуске на 1 145 тестовых объявлениях получены MAE **98,61**
и RMSE **283,69**. Проверка тома показала файл `model.pkl` размером **12 МБ**.

## Запуск API и получение прогноза

Из корня репозитория, в терминале с заданными переменными `S3_BUCKET`,
`S3_KEY`, `AWS_ACCESS_KEY_ID` и `AWS_SECRET_ACCESS_KEY`, выполните:

```bash
docker compose up --build
```

Сервис `train` обучает модель и сохраняет `model.pkl` в общий том.
После завершения `train` с кодом `0` запускается `api`: при старте он
загружает пайплайн из `/app/artifacts/model.pkl`. Когда в логах появится
`Application startup complete`, откройте второй терминал и отправьте запрос:

```bash
curl -i -X POST http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{
    "latitude": 51.434110,
    "longitude": -0.161020,
    "accommodates": 2,
    "bathrooms": 1.0,
    "bedrooms": 1.0,
    "beds": 1.0,
    "minimum_nights": 1,
    "neighbourhood_cleansed": "Wandsworth",
    "property_type": "Entire serviced apartment",
    "room_type": "Entire home/apt"
  }'
```

В проверенном запуске API вернул `HTTP/1.1 200 OK` и прогноз цены за ночь:

```json
{"prediction": 130.9551896825396}
```

## ДЗ2. Регистрация экспериментов в MLflow

### Описание

В ноутбуке `04_mlflow.ipynb` реализована регистрация экспериментов с использованием MLflow.

Для обучения используются функции из `train.py`:

- `prepare_data()` — подготовка данных и разделение на train/test;
- `build_pipeline()` — создание sklearn Pipeline;
- `evaluate_model()` — расчёт метрик MAE и RMSE.

Для каждого запуска сохраняются гиперпараметры модели, метрики на тестовой выборке и обученный Pipeline в формате `model.pkl`.

### Установка зависимостей

```bash
python -m pip install -r requirements-mlflow.txt
```

### Настройка доступа к S3

Для доступа к Yandex Object Storage необходимо задать переменные окружения или создать локальный файл `.env` в корне проекта.

Пример содержимого `.env`:

```dotenv
AWS_ACCESS_KEY_ID=<your_access_key_id>
AWS_SECRET_ACCESS_KEY=<your_secret_access_key>
```

Файл `.env` исключён из Git через `.gitignore`.

### Запуск

1. Открыть `04_mlflow.ipynb` в VS Code или Jupyter Notebook.
2. Выбрать Python-окружение с установленными зависимостями.
3. Последовательно выполнить все ячейки (Run All).

Отдельный MLflow-сервер и Docker для запуска не требуются.

### Хранение результатов

- `mlflow.db` — локальная база данных SQLite с информацией
  об экспериментах, параметрах и метриках.
- `mlruns/` — локальное хранилище артефактов запусков.

Локальные результаты MLflow исключены из Git.
При повторном выполнении ноутбука создаются новые запуски.

### Результаты экспериментов

| n_estimators | min_samples_leaf | MAE | RMSE |
|---:|---:|---:|---:|
| 100 | 3 | 98.61 | 283.70 |
| 200 | 3 | 100.06 | 291.08 |
| 100 | 5 | **97.22** | **275.01** |

Лучший результат среди рассмотренных конфигураций показала модель Random Forest с `n_estimators=100` и `min_samples_leaf=5`.

Сравнение результатов реализовано в ноутбуке с помощью `mlflow.search_runs()`.