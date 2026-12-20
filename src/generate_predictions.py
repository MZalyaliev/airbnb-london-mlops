import pickle
from pathlib import Path

from src.data import read_data
from src.preprocessing import CATEGORICAL, NUMERIC


def main():
    output = Path("predictions")
    output.mkdir(exist_ok=True)
    with Path("artifacts/model.pkl").open("rb") as file:
        pipeline = pickle.load(file)

    data = read_data().drop_duplicates()
    columns = ["listing_id", *NUMERIC, *CATEGORICAL]

    for date, filename in [("2026-06-19", "base.csv"), ("2026-09-17", "new.csv")]:
        sample = data[data["snapshot_date"] == date]
        if sample.empty:
            raise ValueError(f"Нет данных за {date}")
        result = sample[["listing_id", "snapshot_date", "room_type", "price"]].copy()
        result["price_gbp"] = pipeline.predict(sample[columns])
        result.to_csv(output / filename, index=False)
        print(f"{filename}: {len(result)}")


if __name__ == "__main__":
    main()
