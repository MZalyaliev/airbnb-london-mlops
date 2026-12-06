import os
from pathlib import Path

import boto3
import pandas as pd
from botocore.exceptions import BotoCoreError, ClientError


def read_s3_csv(bucket, key):
    s3 = boto3.client(
        "s3",
        endpoint_url=os.getenv("S3_ENDPOINT_URL", "https://storage.yandexcloud.net"),
        region_name=os.getenv("AWS_DEFAULT_REGION", "ru-central1"),
    )
    response = s3.get_object(Bucket=bucket, Key=key)
    with response["Body"] as body:
        return pd.read_csv(body, dtype={"listing_id": "string"})


def read_data():
    bucket = os.getenv("S3_BUCKET", "mlops26-course-bucket")
    key = os.getenv("S3_KEY", "prepared/listings.csv")

    try:
        return read_s3_csv(bucket, key)
    except (BotoCoreError, ClientError, OSError) as error:
        local_path = Path(os.getenv("S3_LOCAL_CSV", f"data/{Path(key).name}"))
        print(f"{type(error).__name__}: читаем локальный файл {local_path}")
        return pd.read_csv(local_path, dtype={"listing_id": "string"})
