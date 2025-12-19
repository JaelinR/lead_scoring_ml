# infer.py

from .persistence import load_model
from .data_loader import load_clean_leads
import pandas as pd


def run_inference(model_path, source="sql", csv_path=None, db_config=None, output_path="scored_leads.csv"):
    model = load_model(model_path)

    if source == "csv":
        if csv_path is None:
            raise ValueError("csv_path must be provided when source='csv'")
        df = pd.read_csv(csv_path)

    elif source == "sql":
        if db_config is None:
            raise ValueError("db_config must be provided when source='sql'")
        df = load_clean_leads(
            host=db_config["host"],
            port=db_config["port"],
            user=db_config["user"],
            password=db_config["password"],
            database=db_config["database"],
        )

    else:
        raise ValueError("source must be 'csv' or 'sql'")

    if "booked" in df.columns:
        df = df.drop(columns=["booked"])

    required_cols = ["lead_id", "source", "contacted", "responded", "created_at"]
    missing = [c for c in required_cols if c not in df.columns]

    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    booking_probability = model.predict_proba(df)[:, 1]
    predicted_label = model.predict(df)

    output = pd.DataFrame({
        "lead_id": df["lead_id"],
        "booking_probability": booking_probability,
        "predicted_label": predicted_label
    })

    output.to_csv(output_path, index=False)

    return output
