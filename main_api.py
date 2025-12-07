from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
import requests
import json
import os

app = FastAPI(
    title="Copper Missing Value Imputation API",
    description="Fills missing input values for copper LCA routes and forwards data to Brightway Engine.",
    version="1.0.0"
)

# ✅ Load trained models
MODEL_PATHS = {
    "cu_primary_global": "models/xgb_imputer_cu_primary_global.joblib",
    "cu_secondary_global": "models/xgb_imputer_cu_secondary_global.joblib"
}

MODELS = {}
for route, path in MODEL_PATHS.items():
    if os.path.exists(path):
        MODELS[route] = joblib.load(path)
        print(f"✅ Loaded model for {route}")
    else:
        print(f"⚠️ Model not found for {route}: {path}")


# ✅ Helper functions

def impute_missing_values(route_name: str, input_data: dict):
    """Fill missing numeric values using ML + fallback mean."""
    if route_name not in MODELS:
        raise ValueError(f"No trained model for route '{route_name}'")

    model_dict = MODELS[route_name]
    df = pd.DataFrame([input_data])
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    df_numeric = df[numeric_cols].replace({None: np.nan})

    # Pre-impute with mean to avoid XGB errors
    imputer = SimpleImputer(strategy="mean")
    df_filled = pd.DataFrame(imputer.fit_transform(df_numeric), columns=df_numeric.columns)

    # Use trained models to predict missing values
    for col in df_numeric.columns:
        if df_numeric[col].isna().any():
            if col in model_dict:
                try:
                    preds = model_dict[col].predict(df_filled.drop(columns=[col]))
                    df_filled[col] = np.where(df_numeric[col].isna(), preds, df_numeric[col])
                except:
                    df_filled[col].fillna(df_filled[col].mean(), inplace=True)
            else:
                df_filled[col].fillna(df_filled[col].mean(), inplace=True)

    df_filled.fillna(df_filled.mean(), inplace=True)
    df_filled = df_filled.clip(lower=0)

    for col in df.columns:
        if col not in numeric_cols:
            df_filled[col] = df[col]

    return df_filled.to_dict(orient="records")[0]


def flatten_inputs(payload: dict) -> dict:
    """Combine all process stages into a single flat dict."""
    return {
        **payload["inputs"].get("mining", {}),
        **payload["inputs"].get("extraction", {}),
        **payload["inputs"].get("manufacturing", {})
    }


def rebuild_payload(payload: dict, imputed: dict) -> dict:
    """Rebuild payload into the same structured format."""
    for stage in payload["inputs"]:
        for key in payload["inputs"][stage]:
            val = imputed.get(key, payload["inputs"][stage][key])
            if val is None or (isinstance(val, float) and np.isnan(val)):
                val = payload["inputs"][stage][key]
            try:
                payload["inputs"][stage][key] = float(val)
            except:
                payload["inputs"][stage][key] = 0.0
    return payload


# ✅ API Models
class CopperPayload(BaseModel):
    projectId: str
    scenarioId: str
    metal: str
    route: str
    stage: str
    functionalUnit_kg: float
    inputs: dict


# ✅ Main API Endpoint
@app.post("/impute/copper", tags=["Copper Imputation"])
async def impute_copper(payload: CopperPayload):
    """Fill missing copper LCA input values and forward to Brightway Engine."""
    try:
        route = payload.route
        if route not in MODELS:
            raise HTTPException(status_code=400, detail=f"Unsupported route '{route}'")

        flat_inputs = flatten_inputs(payload.dict())
        imputed = impute_missing_values(route, flat_inputs)
        final_payload = rebuild_payload(payload.dict(), imputed)

        # Forward to Brightway Engine
        brightway_url = "https://brightway-engine.onrender.com/copper/run"
        try:
            response = requests.post(brightway_url, json=final_payload, timeout=15)
            response.raise_for_status()
            brightway_result = response.json()
        except Exception as e:
            brightway_result = {"error": f"Failed to forward to Brightway Engine: {str(e)}"}

        return {
            "status": "success",
            "message": f"Missing values filled successfully for route '{route}'.",
            "filled_payload": final_payload,
            "brightway_response": brightway_result
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error: {str(e)}")


@app.get("/", tags=["Health Check"])
async def root():
    return {"status": "ok", "message": "Copper Imputation API running successfully!"}
