from google.colab import drive
drive.mount('/content/drive')
import os
os.chdir("/content/drive/My Drive/Colab Notebooks")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
dataset = pd.read_excel('Mobile_MLR_Dataset.xlsx')
dataset
X = dataset.drop('Price', axis=1)
y = dataset['Price']
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

ct = ColumnTransformer(
    transformers=[('encoder', OneHotEncoder(drop='first'), ['Brand'])],
    remainder='passthrough'
)

X = ct.fit_transform(X)
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=0
)
from sklearn.linear_model import LinearRegression

regressor = LinearRegression()
regressor.fit(X_train, y_train)
y_pred = regressor.predict(X_test)

print("Predicted Values:\n", y_pred)
from sklearn.metrics import r2_score

r2 = r2_score(y_test, y_pred)
print("R2 Score:", r2)
import pickle
pickle.dump(regressor, open('mobile_price_model.pkl', 'wb'))
from google.colab import files
files.download('mobile_price_model.pkl')