import pandas as pd
from sklearn.model_selection import train_test_split


def load_titanic() -> tuple[pd.DataFrame, pd.Series]:

    df = pd.read_csv("dat/raw/titanic.csv")

    y = df["Survived"]
    X = df.drop(columns=["Survived"])

    return X, y


def split_data(X, y, test_size: float = 0.2, random_state: int = 42):

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
    return X_train, X_test, y_train, y_test