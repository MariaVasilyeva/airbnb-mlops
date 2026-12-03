from contextlib import closing

import boto3
import pandas as pd


def read_s3_csv(bucket: str, key: str) -> pd.DataFrame:
    """Прочитать CSV из Yandex Object Storage."""
    s3 = boto3.client(
        "s3",
        endpoint_url="https://storage.yandexcloud.net",
        region_name="ru-central1",
    )
    response = s3.get_object(Bucket=bucket, Key=key)

    with closing(response["Body"]) as body:
        return pd.read_csv(body)