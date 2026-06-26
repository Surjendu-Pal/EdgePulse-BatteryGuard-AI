"""
EdgePulse BatteryGuard AI - Sample Prediction

Run:
    python predict_sample.py
"""

import json
from pathlib import Path

import joblib
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
MODEL_FILE = BASE_DIR / "battery_anomaly_pipeline.pkl"


def load_model():
    bundle = joblib.load(MODEL_FILE)
    return bundle["pipeline"], bundle["feature_cols"]


def risk_from_score(score: float) -> str:
    # IsolationForest decision_function: lower score = more anomalous
    if score < -0.08:
        return "CRITICAL"
    if score < 0.02:
        return "WARNING"
    return "NORMAL"


def predict_one(sample: dict) -> dict:
    pipeline, feature_cols = load_model()

    row = pd.DataFrame([sample])
    missing = [col for col in feature_cols if col not in row.columns]
    if missing:
        raise ValueError(f"Missing required feature(s): {missing}")

    raw_prediction = pipeline.predict(row[feature_cols])[0]
    score = float(pipeline.decision_function(row[feature_cols])[0])
    status = "ANOMALY" if raw_prediction == -1 else "NORMAL"

    # Human-friendly risk label
    risk_level = risk_from_score(score)

    explanation = []
    if sample.get("temperature", 0) > 45:
        explanation.append("Cell temperature is higher than expected.")
    if abs(sample.get("voltage_delta_from_pack_avg", 0)) > 0.08:
        explanation.append("Voltage imbalance detected compared with pack average.")
    if sample.get("temp_delta_from_pack_avg", 0) > 5:
        explanation.append("Cell is heating faster than neighboring cells.")
    if sample.get("internal_resistance_proxy", 0) > 0.045:
        explanation.append("Internal resistance proxy is abnormal.")

    if not explanation:
        explanation.append("Pattern is close to normal battery-cell behavior.")

    return {
        "status": status,
        "risk_level": risk_level,
        "anomaly_score": round(score, 5),
        "battery_health_score": max(0, min(100, round((score + 0.15) * 350, 2))),
        "explanation": explanation,
        "suggested_action": (
            "Reduce load and inspect the cell immediately."
            if risk_level == "CRITICAL"
            else "Monitor cell trend and schedule inspection."
            if risk_level == "WARNING"
            else "Continue normal operation."
        ),
    }


if __name__ == "__main__":
    # Demo abnormal cell sample
    sample = {
        "voltage": 3.48,
        "current": 32.5,
        "temperature": 52.6,
        "soc": 61.2,
        "charge_rate_c": 0.65,
        "internal_resistance_proxy": 0.064,
        "temp_rise_rate": 0.21,
        "voltage_delta_from_pack_avg": -0.18,
        "temp_delta_from_pack_avg": 9.4,
        "cell_imbalance_score": 25.52,
    }

    result = predict_one(sample)
    print(json.dumps(result, indent=2))
