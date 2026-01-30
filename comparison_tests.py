import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
from softmax import SoftmaxRegression
from logistic_regression import LogisticRegression

df = pd.read_csv('Iris.csv')
X = df[['SepalLengthCm', 'SepalWidthCm', 'PetalLengthCm', 'PetalWidthCm']].to_numpy() #'SepalWidthCm', exluded
y = df['Species'].to_numpy()
scaler = StandardScaler()
X = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=1234)

def accuracy(y_true, y_pred):
    return np.sum(y_true == y_pred) / len(y_true)

soft = SoftmaxRegression(lr=0.01, n_iters=1000)
soft.fit(X_train, y_train)
predictions = soft.predict(X_test)

print("Accuracy: ", accuracy(y_test, predictions))

logistic = LogisticRegression(lr=0.01, n_iters=1000)
logistic.fit(X_train, y_train)
predictions2 = logistic.predict(X_test)
print("Accuracy: ", accuracy(y_test, predictions2))