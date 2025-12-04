import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import r2_score, accuracy_score


# loading dataset
df = pd.read_csv("nba_players.csv")
print(df.columns)

# input/output columns
X = df[['player_height']]
y = df['pts']

# Linear Regression
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

print(model.intercept_)
print(model.coef_)

y_pred = model.predict(X_test) # prediction 

predictions = pd.DataFrame({
    'Actual': y_test,
    'Prediction': y_pred
})

print(predictions.head())

r2 = r2_score(y_test, y_pred)
print("R-squared: ", r2)


# Logisitic Regression
df['high_scorer'] = (df['pts'] > 10).astype(int)

X = df[['player_height']] 
y = df['high_scorer'] # the binary output

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

log_model = LogisticRegression()
log_model.fit(X_train, y_train)


y_pred = log_model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))