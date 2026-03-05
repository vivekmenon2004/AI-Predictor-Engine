from google.colab import drive
drive.mount('/content/drive')
import os
os.chdir("/content/drive/My Drive/Colab Notebooks")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
dataset = pd.read_excel("Mobile_Usage_SLR_Dataset.xlsx")
dataset = dataset.dropna()
X = dataset.iloc[:, 0:1].values   # YearsExperience
y = dataset.iloc[:, 1].values     # Salary
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=0
)
from sklearn.linear_model import LinearRegression

regressor = LinearRegression()
regressor.fit(X_train, y_train)
y_pred = regressor.predict(X_test)
regressor.predict([[2]])
regressor.score(X, y)
plt.scatter(X_train, y_train, color="red")
plt.plot(X_train, regressor.predict(X_train), color="blue")
plt.title("Salary vs Experience (Training Set)")
plt.xlabel("Years of Experience")
plt.ylabel("Salary")
plt.show()