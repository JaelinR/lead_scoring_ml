# main.py

from lead_scoring.data_loader import load_clean_leads
from lead_scoring.train import logistic_regression_train, random_forest_train
from lead_scoring.evaluate import recall, precision, roc_auc
from lead_scoring.persistence import save_model
from lead_scoring.infer import run_inference
from pathlib import Path


def run_pipeline():
    df = load_clean_leads(
        host="localhost",
        port="3306",
        user="root",
        password="",
        database="lead_gen"
    )

    log_model, X_log, y_log = logistic_regression_train(df)
    rf_model, X_rf, y_rf = random_forest_train(df)

    log_scores = {
        "recall": recall(log_model, X_log, y_log),
        "precision": precision(log_model, X_log, y_log),
        "roc_auc": roc_auc(log_model, X_log, y_log)
    }

    rf_scores = {
        "recall": recall(rf_model, X_rf, y_rf),
        "precision": precision(rf_model, X_rf, y_rf),
        "roc_auc": roc_auc(rf_model, X_rf, y_rf)
    }

    print("Logistic Regression scores:", log_scores)
    print("Random Forest scores:", rf_scores)

    if rf_scores["roc_auc"] >= log_scores["roc_auc"]:
        best_model = rf_model
        best_name = "random_forest"
    else:
        best_model = log_model
        best_name = "logistic_regression"

    # persist best model
    base_dir = Path(__file__).resolve().parent
    model_dir = base_dir / "model"
    model_dir.mkdir(exist_ok=True)
    
    model_path = model_dir / f"{best_name}_lead_scoring.joblib"
    save_model(best_model, model_path)

    print(f"Best model saved to {model_path}")

    run_inference(
        model_path=model_path,
        source="sql",
        db_config={
            "host": "localhost",
            "port": "3306",
            "user": "root",
            "password": "",
            "database": "lead_gen"
        },
        output_path="scored_leads.csv"
    )

    print("Inference complete. Results saved to scored_leads.csv")


if __name__ == "__main__":
    run_pipeline()

    
    