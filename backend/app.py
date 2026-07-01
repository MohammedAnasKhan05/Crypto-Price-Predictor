from flask import Flask, request, jsonify
import pickle
import pandas as pd
import numpy as np
from flask_cors import CORS
import os

app = Flask(__name__)
CORS(app)  # Enable CORS for the entire app

MODEL_PATH = os.path.join(os.path.dirname(__file__), "Model_predict", "crypto_data.pkl")

with open(MODEL_PATH, "rb") as f:
    model_data = pickle.load(f)

print("PKL type:", type(model_data))
print("PKL keys:", model_data.keys())

models = model_data['models']
scalers = model_data.get('scalers', {})
log_scaled = model_data.get('log_scaled', {})

feature_names = ["open", "high", "low", "close", "volume", "market_cap", "sma_7", "sma_30", "rsi", "macd"]

@app.route("/predict", methods=["POST", "OPTIONS"])
def predict():
    if request.method == "OPTIONS":
        return jsonify({"message": "CORS preflight request accepted"}), 200  # Handling CORS preflight
    
    # Parse and validate request JSON
    try:
        data = request.get_json(force=True)
    except Exception:
        return jsonify({"error": "Invalid JSON payload"}), 400

    symbol = data.get("symbol")
    features = data.get("features")

    if not symbol or features is None:
        return jsonify({"error": "Missing 'symbol' or 'features' in request body"}), 400

    symbol = str(symbol).strip().upper()

    if symbol not in models:
        return jsonify({"error": f"Symbol not recognized. Choose from: {list(models.keys())}"}), 400

    # Build feature DataFrame. Accept either a list (ordered) or a dict (feature_name -> value)
    if isinstance(features, dict):
        feature_df = pd.DataFrame([[features.get(fn) for fn in feature_names]], columns=feature_names)
    else:
        # if user sends a plain list, try to create DataFrame directly
        try:
            feature_df = pd.DataFrame([features])
        except Exception as e:
            return jsonify({"error": f"Invalid features format: {e}"}), 400

    # Apply scaler if present
    scaler = scalers.get(symbol)
    if scaler is not None:
        try:
            feature_df = scaler.transform(feature_df)
        except Exception as e:
            return jsonify({"error": f"Scaler transform failed: {e}"}), 500

    model = models.get(symbol)
    is_log_scaled = log_scaled.get(symbol, False)

    try:
        y_pred_scaled = model.predict(feature_df)[0]
        if is_log_scaled:
            y_pred = float(np.expm1(y_pred_scaled))
        else:
            y_pred = float(y_pred_scaled)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

    return jsonify({"prediction": y_pred})

if __name__ == "__main__":
    print("Backend running at http://127.0.0.1:5000")
    app.run(debug=True)
