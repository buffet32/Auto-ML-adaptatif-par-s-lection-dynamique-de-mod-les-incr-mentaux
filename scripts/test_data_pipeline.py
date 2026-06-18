import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.config import TRAIN_FILE
from app.data_loader import load_dataframe, split_features_target, infer_column_types

def main():
    df = load_dataframe(TRAIN_FILE)
    X, y = split_features_target(df)

    print("Shape X:", X.shape)
    print("Shape y:", y.shape)

    cat_cols, num_cols = infer_column_types(df)
    print("Categorical columns:", cat_cols)
    print("Numeric columns:", num_cols)

    print("\nFirst row of X:")
    print(X.iloc[0].to_dict())

    print("\nFirst y:")
    print(y.iloc[0])

if __name__ == "__main__":
    main()