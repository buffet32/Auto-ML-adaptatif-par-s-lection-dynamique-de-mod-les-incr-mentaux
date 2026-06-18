from app.config import TRAIN_FILE, TEST_FILE
from app.data_loader import load_dataframe, infer_column_types


def main():
    train_df = load_dataframe(TRAIN_FILE)
    test_df = load_dataframe(TEST_FILE)

    print("Train shape:", train_df.shape)
    print("Test shape :", test_df.shape)

    print("\nColumns:")
    print(train_df.columns.tolist())

    cat_cols, num_cols = infer_column_types(train_df)
    print("\nCategorical columns:")
    print(cat_cols)

    print("\nNumeric columns:")
    print(num_cols)

    print("\nTarget distribution train:")
    print(train_df["label"].value_counts(normalize=True))

    print("\nMissing values train:")
    print(train_df.isnull().sum().sort_values(ascending=False).head(20))


if __name__ == "__main__":
    main()