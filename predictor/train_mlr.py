import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer

BASE_DIR = Path(__file__).resolve().parent.parent
EXCEL_PATH = BASE_DIR / "Excel Files" / "Mobile_MLR_Dataset.xlsx"
MODEL_DIR = Path(__file__).resolve().parent / "models"
MODEL_PATH = MODEL_DIR / "mlr_model.pkl"
ENCODER_PATH = MODEL_DIR / "mlr_encoder.pkl"

# Load data
df = pd.read_excel(EXCEL_PATH)
print("Columns:", df.columns.tolist())

# Features and Target
# Features: Brand, RAM_GB, Storage_GB, Battery_mAh, Camera_MP, Display_Inch, Processor_GHz
FEATURE_COLS = [
    "Brand", "RAM_GB", "Storage_GB", "Battery_mAh", 
    "Camera_MP", "Display_Inch", "Processor_GHz"
]
X = df[FEATURE_COLS]
y = df["Price"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Preprocessing: OneHotEncoder for 'Brand'
categorical_features = ["Brand"]
preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)
    ],
    remainder="passthrough"
)

# Fit preprocessor and transform data
X_train_transformed = preprocessor.fit_transform(X_train)
X_test_transformed = preprocessor.transform(X_test)

# Train model
model = LinearRegression()
model.fit(X_train_transformed, y_train)

# Evaluation
score = model.score(X_test_transformed, y_test)
print(f"MLR Test Score (R2): {score:.4f}")

# Save objects
MODEL_DIR.mkdir(parents=True, exist_ok=True)
joblib.dump(model, MODEL_PATH)
joblib.dump(preprocessor, ENCODER_PATH)

print(f"\nModel saved   -> {MODEL_PATH}")
print(f"Encoder saved -> {ENCODER_PATH}")
