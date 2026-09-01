import pandas as pd
from sklearn.model_selection import train_test_split

def load_titanic() -> tuple[pd.DataFrame, pd.Series]:

    df = pd.read_csv("data/raw/titanic.csv")

    y = df["Survived"]
    X = df.drop(columns=["Survived"])

    return X, y

def split_data(X, y, test_size: float = 0.2, random_state: int = 42):
    # TODO: use train_test_split(X, y, test_size=..., random_state=..., stratify=y)
    # pesquise rapidamente: por que usar stratify=y aqui é importante
    # (você já sabe a teoria de classes desbalanceadas — é exatamente isso)
    pass