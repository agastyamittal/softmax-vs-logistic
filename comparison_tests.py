import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns
from softmax import SoftmaxRegression
from logistic_regression import LogisticRegression

df = pd.read_csv('mobile.csv')
X = df.drop(columns=['price_range', "m_dep"]).to_numpy() #clock speed
y = df['price_range'].to_numpy()
scaler = StandardScaler()
X = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=4)

def accuracy(y_true, y_pred):
    return np.sum(y_true == y_pred) / len(y_true)

soft = SoftmaxRegression(lr=0.05, n_iters=8000)
soft.fit(X_train, y_train)
predictions = soft.predict(X_test)

print("Accuracy: ", accuracy(y_test, predictions))

logistic = LogisticRegression(lr=0.05, n_iters=8000)
logistic.fit(X_train, y_train)
predictions2 = logistic.predict(X_test)
print("Accuracy: ", accuracy(y_test, predictions2))

fig, axes = plt.subplots(nrows=5, ncols=4, figsize=(12, 15))
axes = axes.flatten()
for i in range(20):
    ax = axes[i]
    ax.scatter(X[:, i], y, color="b", marker="o", s=30)
    ax.set_title(f"Feature X[:, {i}]")
    ax.set_xlabel(f"X{i}")
    ax.set_ylabel("y")
plt.tight_layout()
plt.show()

plt.figure(figsize=(12, 15))
sns.heatmap(df.corr(method="spearman"), annot=True)
plt.show()