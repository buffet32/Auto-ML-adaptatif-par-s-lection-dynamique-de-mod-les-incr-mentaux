import pandas as pd
from typing import Iterator, Tuple, Dict, Any
from app.config import TARGET_COL, DROP_COLS


def load_dataframe(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df


def split_features_target(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    if TARGET_COL not in df.columns:
        raise ValueError(f"Target column '{TARGET_COL}' not found in dataframe.")

    cols_to_drop = [TARGET_COL] + DROP_COLS
    X = df.drop(columns=cols_to_drop, errors="ignore")
    y = df[TARGET_COL].astype(int)

    return X, y


def dataframe_to_stream(df: pd.DataFrame) -> Iterator[Tuple[Dict[str, Any], int]]:
    X, y = split_features_target(df)

    for i in range(len(X)):
        row_dict = X.iloc[i].to_dict()
        target = int(y.iloc[i])
        yield row_dict, target


def infer_column_types(df: pd.DataFrame):
    X, _ = split_features_target(df)
    categorical_cols = X.select_dtypes(include=["object"]).columns.tolist()
    numeric_cols = X.select_dtypes(include=["number", "bool"]).columns.tolist()
    return categorical_cols, numeric_cols