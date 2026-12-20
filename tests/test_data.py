from io import BytesIO
from unittest.mock import Mock

import pandas as pd
import pytest
from botocore.exceptions import EndpointConnectionError

from src import data
from train import train


def test_read_s3(monkeypatch, listings):
    client = Mock()
    client.get_object.return_value = {"Body": BytesIO(listings.to_csv(index=False).encode())}
    monkeypatch.setattr(data.boto3, "client", Mock(return_value=client))
    monkeypatch.setenv("S3_BUCKET", "test-bucket")
    monkeypatch.setenv("S3_KEY", "prepared/listings.csv")

    result = data.read_data()

    client.get_object.assert_called_once_with(Bucket="test-bucket", Key="prepared/listings.csv")
    pd.testing.assert_frame_equal(result, listings.astype({"listing_id": "string"}))


def test_local_csv(monkeypatch, tmp_path, listings):
    path = tmp_path / "listings.csv"
    listings.to_csv(path, index=False)
    error = EndpointConnectionError(endpoint_url="https://s3.example.test")
    monkeypatch.setattr(data, "read_s3_csv", Mock(side_effect=error))
    monkeypatch.setenv("S3_LOCAL_CSV", str(path))

    result = data.read_data()

    assert result["listing_id"].tolist() == listings["listing_id"].tolist()


@pytest.fixture
def training_run(monkeypatch, listings):
    rows = listings.assign(
        snapshot_date=["2026-03-21", "2026-06-19", "2026-09-17"] * 2,
        price=[120, 65, 230, 100, 320, 145],
    )
    rows.loc[1, "listing_id"] = "007"
    raw = pd.concat([rows, rows.iloc[[0]]], ignore_index=True)

    model = Mock()
    model.predict.side_effect = lambda X: [100.0] * len(X)
    save = Mock()
    monkeypatch.setattr(train, "read_data", lambda: raw)
    monkeypatch.setattr(train, "build_pipeline", lambda: model)
    monkeypatch.setattr(train, "save_artifacts", save)

    train.main()
    return model, save.call_args.args[1]


def test_drop_duplicates(training_run):
    _, report = training_run
    assert report["source_rows"] == 7
    assert report["duplicates_removed"] == 1
    assert report["train"]["rows"] == 2
    assert report["validation"]["rows"] == 2
    assert report["test"]["rows"] == 2


def test_temporal_split(training_run):
    model, report = training_run
    X_train, y_train = model.fit.call_args.args
    val, test = model.predict.call_args_list

    assert report["train"]["date"] == "2026-03-21"
    assert report["validation"]["date"] == "2026-06-19"
    assert report["test"]["date"] == "2026-09-17"
    assert X_train["listing_id"].tolist() == ["007", "104"]
    assert y_train.tolist() == [120, 100]
    assert val.args[0]["listing_id"].tolist() == ["007", "105"]
    assert test.args[0]["listing_id"].tolist() == ["103", "106"]
