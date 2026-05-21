import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from ml.model import get_model

df = pd.read_csv("data/dataset.csv")

X = df.iloc[:, :-1]
y = df.iloc[:, -1]

feature_names = X.columns

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

model = get_model()
model.fit(X_train, y_train)

pred = model.predict(X_test)

print("MSE:", mean_squared_error(y_test, pred))

# SAVE model + features
joblib.dump(model, "ml/model.pkl")
joblib.dump(feature_names, "ml/features.pkl")