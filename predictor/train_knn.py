import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
import joblib
from pathlib import Path

BASE_DIR    = Path(__file__).resolve().parent.parent
EXCEL_PATH  = BASE_DIR / "Excel Files" / "knn_mobile_dataset_yes_no (1).xlsx"
MODEL_DIR   = Path(__file__).resolve().parent / "models"
MODEL_PATH  = MODEL_DIR / "knn_model.pkl"
SCALER_PATH = MODEL_DIR / "knn_scaler.pkl"

# Load data
df = pd.read_excel(EXCEL_PATH)
print("Columns:", df.columns.tolist())

# Features: Age, Monthly_Income, Spending_Score
FEATURE_COLS = ["Age", "Monthly_Income", "Spending_Score"]
X = df[FEATURE_COLS].copy()
y = df["Purchased"].map({"Yes": 1, "No": 0})

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

# Train model
model = KNeighborsClassifier(n_neighbors=5)
model.fit(X_train_scaled, y_train)

# Evaluate
y_pred = model.predict(X_test_scaled)
acc = accuracy_score(y_test, y_pred)
print(f"KNN Accuracy: {acc:.4f}")

# Save objects
MODEL_DIR.mkdir(parents=True, exist_ok=True)
joblib.dump(model, MODEL_PATH)
joblib.dump(scaler, SCALER_PATH)

print(f"Model saved -> {MODEL_PATH}")
print(f"Scaler saved -> {SCALER_PATH}")
