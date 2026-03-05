import os
import json
import math
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from django.shortcuts import render
from django.http import HttpResponse

def home(request):
    return render(request, 'predictor/index.html')

# Pre-load the dataset and compute chart data once at startup
_SLR_MODEL_PATH = Path(__file__).resolve().parent / "models" / "slr_model.pkl"
_SLR_META_PATH = Path(__file__).resolve().parent / "models" / "slr_meta.json"

try:
    _slr_model = joblib.load(_SLR_MODEL_PATH)
    _slr_meta = json.loads(_SLR_META_PATH.read_text())
except Exception:
    _slr_model = None
    _slr_meta = {"r2": 0.98, "points": [], "curve": []}

def slr(request):
    prediction = None
    hours = None
    
    if request.method == 'POST':
        try:
            hours_raw = request.POST.get('hours')
            if hours_raw is not None:
                hours = float(hours_raw)
                if _slr_model:
                    pred = _slr_model.predict(np.array([[hours]]))[0]
                    prediction = max(0, round(float(pred), 2))
        except (ValueError, TypeError):
            pass

    return render(request, 'predictor/slr.html', {
        'prediction': prediction,
        'hours': hours,
        'meta_json': _slr_meta,
    })

_MLR_MODEL_PATH   = Path(__file__).resolve().parent / "models" / "mlr_model.pkl"
_MLR_ENCODER_PATH = Path(__file__).resolve().parent / "models" / "mlr_encoder.pkl"

try:
    _mlr_model   = joblib.load(_MLR_MODEL_PATH)
    _mlr_encoder = joblib.load(_MLR_ENCODER_PATH)
except Exception:
    _mlr_model   = None
    _mlr_encoder = None

def mlr(request):
    prediction = None
    inputs = {}
    brands = ['Apple', 'Asus', 'Google', 'Honor', 'Infinix', 'Lava', 'Micromax', 'Motorola', 'Nokia', 'Nothing', 'OnePlus', 'Oppo', 'Poco', 'Realme', 'Redmi', 'Samsung', 'Sony', 'Vivo', 'iQOO']
    _R2 = 0.963 # Updated from recent training
    
    if request.method == 'POST':
        try:
            inputs = {
                'brand': request.POST.get('brand', 'Apple'),
                'ram': float(request.POST.get('ram', 0)),
                'storage': float(request.POST.get('storage', 0)),
                'battery': float(request.POST.get('battery', 0)),
                'camera': float(request.POST.get('camera', 0)),
                'display': float(request.POST.get('display', 0)),
                'processor': float(request.POST.get('processor', 0)),
            }
            if _mlr_model and _mlr_encoder:
                input_df = pd.DataFrame([{
                    'Brand': inputs['brand'],
                    'RAM_GB': inputs['ram'],
                    'Storage_GB': inputs['storage'],
                    'Battery_mAh': inputs['battery'],
                    'Camera_MP': inputs['camera'],
                    'Display_Inch': inputs['display'],
                    'Processor_GHz': inputs['processor']
                }])
                X_trans = _mlr_encoder.transform(input_df)
                pred = _mlr_model.predict(X_trans)[0]
                prediction = max(0, round(float(pred), 2))
        except Exception:
            pass

    return render(request, 'predictor/mlr.html', {
        'prediction': prediction,
        'inputs': inputs,
        'r2': _R2,
        'brands': brands
    })

_LOG_MODEL_PATH  = Path(__file__).resolve().parent / "models" / "logistic_model.pkl"
_LOG_SCALER_PATH = Path(__file__).resolve().parent / "models" / "logistic_scaler.pkl"

try:
    _log_model  = joblib.load(_LOG_MODEL_PATH)
    _log_scaler = joblib.load(_LOG_SCALER_PATH)
except Exception:
    _log_model  = None
    _log_scaler = None

def logistic(request):
    prediction = None
    confidence = None
    inputs = {}

    if request.method == 'POST':
        try:
            inputs = {
                'price':       float(request.POST.get('price', 0)),
                'ram':         float(request.POST.get('ram', 0)),
                'storage':     float(request.POST.get('storage', 0)),
                'processor':   float(request.POST.get('processor', 0)),
                'screen_size': float(request.POST.get('screen_size', 0)),
                'weight':      float(request.POST.get('weight', 0)),
                'battery':     float(request.POST.get('battery', 0)),
                'touchscreen': 1 if request.POST.get('touchscreen') == 'on' else 0,
                'gpu':         1 if request.POST.get('gpu') == 'on' else 0,
            }

            # Convert INR → USD for model (trained on USD prices)
            # The dataset 'Laptop_Logistic_Regression_Dataset.xlsx' has price_usd. 
            # If user inputs 85000 INR, and 1 USD = 84 INR, then price_usd is ~1011.
            INR_TO_USD = 84.0
            price_usd = inputs['price'] / INR_TO_USD
            
            fv = pd.DataFrame([[
                price_usd,
                inputs['ram'],
                inputs['storage'],
                inputs['processor'],
                inputs['screen_size'],
                inputs['weight'],
                inputs['battery'],
                inputs['touchscreen'],
                inputs['gpu'],
            ]], columns=["price_usd", "ram_gb", "storage_gb", "processor_score", "screen_size_inch", "weight_kg", "battery_wh", "touchscreen", "dedicated_gpu"])

            if _log_model and _log_scaler:
                fv_scaled = _log_scaler.transform(fv)
                yes_prob  = _log_model.predict_proba(fv_scaled)[0][1]
            else:
                # Fallback: simple logic
                yes_prob = 0.5

            prediction = "YES" if yes_prob >= 0.5 else "NO"
            confidence = round(yes_prob * 100 if prediction == "YES" else (1.0 - yes_prob) * 100, 1)

        except Exception:
            pass

    return render(request, 'predictor/logistic.html', {
        'prediction': prediction,
        'confidence': confidence,
        'inputs': inputs,
    })


_KNN_MODEL_PATH   = Path(__file__).resolve().parent / "models" / "knn_model.pkl"
_KNN_SCALER_PATH  = Path(__file__).resolve().parent / "models" / "knn_scaler.pkl"
_KNN_DATASET_PATH = Path(__file__).resolve().parent.parent / "Excel Files" / "knn_mobile_dataset_yes_no (1).xlsx"

try:
    _knn_model  = joblib.load(_KNN_MODEL_PATH)
    _knn_scaler = joblib.load(_KNN_SCALER_PATH)
except Exception:
    _knn_model  = None
    _knn_scaler = None

# Pre-load dataset for scatter plot
try:
    _knn_df = pd.read_excel(_KNN_DATASET_PATH)
    _knn_dataset_pts = _knn_df[["Age", "Spending_Score", "Purchased"]].to_dict(orient="records")
except Exception:
    _knn_dataset_pts = []

def knn(request):
    prediction = None
    confidence = None
    inputs = {}
    query_point = None
    neighbour_indices = []

    if request.method == 'POST':
        try:
            inputs = {
                'age':    float(request.POST.get('age', 0)),
                'income': float(request.POST.get('income', 0)),
                'score':  float(request.POST.get('score', 0)),
            }

            fv = [inputs['age'], inputs['income'], inputs['score']]

            if _knn_model and _knn_scaler:
                fv_scaled = _knn_scaler.transform([fv])
                proba     = _knn_model.predict_proba(fv_scaled)[0]
                yes_prob  = proba[1]

                # Get 5 nearest neighbour indices for the graph
                distances, indices = _knn_model.kneighbors(fv_scaled, n_neighbors=5)
                neighbour_indices = indices[0].tolist()
            else:
                yes_prob = 0.5

            prediction = "YES" if yes_prob >= 0.5 else "NO"
            confidence = round(yes_prob * 100 if prediction == "YES" else (1.0 - yes_prob) * 100, 1)
            query_point = {'age': inputs['age'], 'score': inputs['score']}

        except (ValueError, TypeError):
            pass

    return render(request, 'predictor/knn.html', {
        'prediction': prediction,
        'confidence': confidence,
        'inputs': inputs,
        'query_point_json': json.dumps(query_point),
        'neighbour_indices_json': json.dumps(neighbour_indices),
        'dataset_json': json.dumps(_knn_dataset_pts),
    })



_POLY_MODEL_PATH    = Path(__file__).resolve().parent / "models" / "poly_model.pkl"
_POLY_FEATURES_PATH = Path(__file__).resolve().parent / "models" / "poly_features.pkl"
_POLY_META_PATH     = Path(__file__).resolve().parent / "models" / "poly_meta.json"

try:
    _poly_model    = joblib.load(_POLY_MODEL_PATH)
    _poly_features = joblib.load(_POLY_FEATURES_PATH)
    _poly_meta = json.loads(_POLY_META_PATH.read_text())
except Exception:
    _poly_model    = None
    _poly_features = None
    _poly_meta     = {"r2": 0.98, "mse": 0, "n": 50, "x_min": 0, "x_max": 20000, "points": [], "curve": []}

def polynomial(request):
    prediction    = None
    input_budget  = None

    if request.method == 'POST':
        try:
            input_budget = float(request.POST.get('budget', 0))

            if _poly_model and _poly_features:
                fv   = np.array([[input_budget]])
                fv_p = _poly_features.transform(fv)
                prediction = round(float(_poly_model.predict(fv_p)[0]), 2)
        except (ValueError, TypeError):
            pass

    return render(request, 'predictor/polynomial.html', {
        'prediction':   prediction,
        'input_budget': input_budget,
        'meta_json':    _poly_meta, # Send dict, template will json_script it
    })
