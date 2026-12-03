"""Чтение учебного CSV из S3."""
from contextlib import closing

import boto3
import pandas as pd


def read_s3_csv(bucket: str, key: str) -> pd.DataFrame:
    """Прочитать CSV из Yandex Object Storage."""
    client = boto3.client(
        "s3",
        endpoint_url="https://storage.yandexcloud.net",
        region_name="ru-central1",
    )
    try:
        response = client.get_object(Bucket=bucket, Key=key)
        with closing(response["Body"]) as body:
            return pd.read_csv(body)
    finally:
        client.close()