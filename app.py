"""
EdgePulse BatteryGuard AI - FastAPI Model Server

Run:
    uvicorn app:app --reload

Test:
    POST http://127.0.0.1:8000/predict
"""

from pathlib import Path
from typing import List

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel


BASE_DIR = Path(__file__).resolve().parent
MODEL_FILE = BASE_DIR / "battery_anomaly_pipeline.pkl"

bundle = joblib.load(MODEL_FILE)
pipeline = bundle["pipeline"]
feature_cols = bundle["feature_cols"]

app = FastAPI(title="EdgePulse BatteryGuard AI", version="1.0.0")


class BatteryCellReading(BaseModel):
    cell_id: int = 1
    voltage: float
    current: float
    temperature: float
    soc: float
    charge_rate_c: float
    internal_resistance_proxy: float
    temp_rise_rate: float
    voltage_delta_from_pack_avg: float
    temp_delta_from_pack_avg: float
    cell_imbalance_score: float


def risk_from_score(score: float) -> str:
    if score < -0.08:
        return "CRITICAL"
    if score < 0.02:
        return "WARNING"
    return "NORMAL"


def explain(sample: dict) -> List[str]:
    reasons = []
    if sample.get("temperature", 0) > 45:
        reasons.append("Temperature is above normal operating pattern.")
    if abs(sample.get("voltage_delta_from_pack_avg", 0)) > 0.08:
        reasons.append("Voltage imbalance compared with pack average.")
    if sample.get("temp_delta_from_pack_avg", 0) > 5:
        reasons.append("Cell temperature is rising faster than neighboring cells.")
    if sample.get("internal_resistance_proxy", 0) > 0.045:
        reasons.append("Internal resistance proxy is high.")

    return reasons or ["Battery-cell pattern is close to normal behavior."]


@app.get("/")
def root():
    return {
        "message": "EdgePulse BatteryGuard AI model server is running.",
        "endpoints": ["/predict", "/predict-pack"],
    }


@app.post("/predict")
def predict_cell(reading: BatteryCellReading):
    sample = reading.model_dump()
    row = pd.DataFrame([sample])

    raw_prediction = pipeline.predict(row[feature_cols])[0]
    score = float(pipeline.decision_function(row[feature_cols])[0])

    risk_level = risk_from_score(score)
    status = "ANOMALY" if raw_prediction == -1 else "NORMAL"
    health_score = max(0, min(100, round((score + 0.15) * 350, 2)))

    return {
        "cell_id": reading.cell_id,
        "status": status,
        "risk_level": risk_level,
        "anomaly_score": round(score, 5),
        "battery_health_score": health_score,
        "explanation": explain(sample),
        "suggested_action": (
            "Trigger local safety alert, reduce load, and inspect this cell."
            if risk_level == "CRITICAL"
            else "Monitor trend and schedule preventive inspection."
            if risk_level == "WARNING"
            else "Continue normal operation."
        ),
    }


@app.post("/predict-pack")
def predict_pack(readings: List[BatteryCellReading]):
    results = [predict_cell(reading) for reading in readings]
    critical_cells = [r for r in results if r["risk_level"] == "CRITICAL"]
    warning_cells = [r for r in results if r["risk_level"] == "WARNING"]

    pack_status = "CRITICAL" if critical_cells else "WARNING" if warning_cells else "NORMAL"

    return {
        "pack_status": pack_status,
        "total_cells": len(results),
        "critical_cells": [r["cell_id"] for r in critical_cells],
        "warning_cells": [r["cell_id"] for r in warning_cells],
        "cell_results": results,
    }
