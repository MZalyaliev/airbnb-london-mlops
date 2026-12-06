import json
import os
import pickle
from pathlib import Path
from tempfile import TemporaryDirectory

from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

from src.data import read_data
from src.pipeline import build_pipeline
from src.preprocessing import CATEGORICAL, NUMERIC


def save_artifacts(pipeline, report, model_path):
    metrics_path = model_path.with_name("metrics.json")
    if model_path == metrics_path:
        raise ValueError("MODEL_PATH совпадает с путём отчёта metrics.json")
    model_path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=model_path.parent) as directory:
        model = Path(directory) / "model.pkl"
        metrics = Path(directory) / "metrics.json"
        with model.open("wb") as file:
            pickle.dump(pipeline, file)
        metrics.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        model.replace(model_path)
        metrics.replace(metrics_path)


def main():
    raw = read_data()
    df = raw.drop_duplicates()
    columns = ["listing_id", *NUMERIC, *CATEGORICAL]
    train_date = "2026-03-21"
    train = df[df["snapshot_date"] == train_date]
    pipeline = build_pipeline()
    pipeline.fit(train[columns], train["price"])

    report = {
        "source_rows": len(raw),
        "duplicates_removed": len(raw) - len(df),
        "train": {"date": train_date, "rows": len(train)},
    }
    for split, name, date in [
        ("validation", "Валидация", "2026-06-19"),
        ("test", "Тест", "2026-09-17"),
    ]:
        sample = df[df["snapshot_date"] == date]
        pred = pipeline.predict(sample[columns])
        actual = sample["price"]
        mae = mean_absolute_error(actual, pred)
        rmse = root_mean_squared_error(actual, pred)
        r2 = r2_score(actual, pred)
        report[split] = {"date": date, "rows": len(sample), "mae": mae, "rmse": rmse, "r2": r2}
        print(f"{name} ({date}): {len(sample)} объявлений")
        print(f"MAE:  {mae:.4f}")
        print(f"RMSE: {rmse:.4f}")
        print(f"R^2:  {r2:.4f}")

    model_path = Path(os.getenv("MODEL_PATH", "artifacts/model.pkl"))
    save_artifacts(pipeline, report, model_path)
    print(f"Модель сохранена: {model_path}")
    print(f"Метрики сохранены: {model_path.with_name('metrics.json')}")


if __name__ == "__main__":
    main()
