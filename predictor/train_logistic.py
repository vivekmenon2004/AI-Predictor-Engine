import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report
import joblib
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
EXCEL_PATH = BASE_DIR / "Excel Files" / "Laptop_Logistic_Regression_Dataset.xlsx"
MODEL_DIR = Path(__file__).resolve().parent / "models"
MODEL_PATH = MODEL_DIR / "logistic_model.pkl"
SCALER_PATH = MODEL_DIR / "logistic_scaler.pkl"

# Load data
df = pd.read_excel(EXCEL_PATH)
print("Columns:", df.columns.tolist())

# Features: price_usd, ram_gb, storage_gb, processor_score, screen_size_inch, weight_kg, battery_wh, touchscreen, dedicated_gpu
FEATURE_COLS = [
    "price_usd", "ram_gb", "storage_gb", "processor_score",
    "screen_size_inch", "weight_kg", "battery_wh", "touchscreen", "dedicated_gpu"
]

X = df[FEATURE_COLS].copy()
y = df.iloc[:, -1] # 'purchase' column

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train model
model = LogisticRegression()
model.fit(X_train_scaled, y_train)

# Evaluate
y_pred = model.predict(X_test_scaled)
acc = accuracy_score(y_test, y_pred)
print(f"Logistic Accuracy: {acc:.4f}")

# Save objects
MODEL_DIR.mkdir(parents=True, exist_ok=True)
joblib.dump(model, MODEL_PATH)
joblib.dump(scaler, SCALER_PATH)

print(f"Model saved -> {MODEL_PATH}")
print(f"Scaler saved -> {SCALER_PATH}")
