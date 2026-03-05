import pandas as pd
import numpy as np
from sklearn.model_selection import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import r2_score
import joblib
import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
EXCEL_PATH = BASE_DIR / "Excel Files" / "polynomial_dataset_mixed (1).xlsx"
MODEL_DIR = Path(__file__).resolve().parent / "models"
MODEL_PATH = MODEL_DIR / "poly_model.pkl"
FEAT_PATH = MODEL_DIR / "poly_features.pkl"
META_PATH = MODEL_DIR / "poly_meta.json"

# Load data
df = pd.read_excel(EXCEL_PATH)
print("Columns:", df.columns.tolist())

X = df[["Advertising_Budget"]].values
y = df["Monthly_Sales"].values

# Transform
poly = PolynomialFeatures(degree=2)
X_poly = poly.fit_transform(X)

# Train
model = LinearRegression()
model.fit(X_poly, y)

# Evaluate
y_pred = model.predict(X_poly)
r2 = r2_score(y, y_pred)
print(f"Poly R2 Score: {r2:.4f}")

# Save
MODEL_DIR.mkdir(parents=True, exist_ok=True)
joblib.dump(model, MODEL_PATH)
joblib.dump(poly, FEAT_PATH)

# Metadata for visualization
pts = [{"x": float(X[i][0]), "y": float(y[i])} for i in range(len(X))]

x_min, x_max = float(X.min()), float(X.max())
x_line = np.linspace(x_min, x_max, 100).reshape(-1, 1)
x_line_poly = poly.transform(x_line)
y_line = model.predict(x_line_poly)
curve = [{"x": float(x_line[i][0]), "y": float(y_line[i])} for i in range(len(x_line))]

meta = {
    "r2": round(r2, 4),
    "points": pts,
    "curve": curve,
    "n": len(X),
    "x_min": x_min,
    "x_max": x_max
}

with open(META_PATH, "w") as f:
    json.dump(meta, f)

print(f"Model saved -> {MODEL_PATH}")
print(f"Features saved -> {FEAT_PATH}")
print(f"Metadata saved -> {META_PATH}")
print(f"Poly saved   -> {POLY_PATH}")
print(f"Meta saved   -> {MODEL_DIR / 'poly_meta.json'}")
