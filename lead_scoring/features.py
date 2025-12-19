# features.py

from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import FunctionTransformer
import pandas as pd


def add_days_since_created(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["created_at"] = pd.to_datetime(df["created_at"], utc=False)
    reference_time = df["created_at"].max()
    df["days_since_created"] = (reference_time - df["created_at"]).dt.days
    return df


def construct_preprocessor():
    categorical_features = ["source"]
    numeric_features = ["contacted", "responded", "days_since_created"]

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
        ]
    )

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median"))
        ]
    )

    column_preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )

    preprocessor = Pipeline(
        steps=[
            ("feature_engineering", FunctionTransformer(add_days_since_created)),
            ("column_processing", column_preprocessor),
        ]
    )

    return preprocessor
