# Airbnb MLOps

Учебный проект по MLOps в ВШЭ на данных Inside Airbnb. В ноутбуке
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
python -m pip install boto3 pandas ipykernel notebook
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