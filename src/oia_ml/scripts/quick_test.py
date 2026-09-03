from oia_ml.data.loader import load_titanic, split_data

X, y = load_titanic()
print("Shape de X:", X.shape)
print("Distribuição de y:")
print(y.value_counts())

X_train, X_test, y_train, y_test = split_data(X, y)
print("\nX_train:", X_train.shape, "| X_test:", X_test.shape)
print("\nProporção de classes no treino:")
print(y_train.value_counts(normalize=True))
print("\nProporção de classes no teste:")
print(y_test.value_counts(normalize=True))