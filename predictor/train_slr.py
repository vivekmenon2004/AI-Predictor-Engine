import pandas as pd
import numpy as np
import joblib
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
import json

BASE_DIR = Path(__file__).resolve().parent.parent
EXCEL_PATH = BASE_DIR / "Excel Files" / "Mobile_Usage_SLR_Dataset (1).xlsx"
MODEL_DIR = Path(__file__).resolve().parent / "models"
MODEL_PATH = MODEL_DIR / "slr_model.pkl"
META_PATH = MODEL_DIR / "slr_meta.json"

# Load the dataset
df = pd.read_excel(EXCEL_PATH)
df = df.dropna() # Keep this from original to match behavior
print("Dataset columns:", df.columns.tolist())

# Select relevant columns by name
X = df[["Hours_Per_Day"]].values
y = df["Data_Usage_GB"].values

# Train the model
model = LinearRegression()
model.fit(X, y)

# Evaluate
y_pred = model.predict(X)
r2 = r2_score(y, y_pred)
print(f"R2 Score: {r2:.4f}")

# Save the model
MODEL_DIR.mkdir(parents=True, exist_ok=True)
joblib.dump(model, MODEL_PATH)

# Prepare metadata for visualization
# Sample points for the scatter plot
idx = np.linspace(0, len(X) - 1, min(40, len(X))).astype(int)
pts = [{"x": float(X[i][0]), "y": float(y[i])} for i in idx]

# Generate points for the regression line
x_min, x_max = float(X.min()), float(X.max())
x_line = np.linspace(x_min, x_max, 100).reshape(-1, 1)
y_line = model.predict(x_line)
curve = [{"x": float(x_line[i][0]), "y": float(y_line[i])} for i in range(len(x_line))]

meta = {
    "r2": round(r2, 4),
    "points": pts,
    "curve": curve
}
(MODEL_DIR / "slr_meta.json").write_text(json.dumps(meta, indent=4))
print(f"Meta saved  -> {MODEL_DIR / 'slr_meta.json'}")
