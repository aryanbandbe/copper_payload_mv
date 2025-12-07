import json
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer

# ✅ Load trained models for both copper routes
MODELS = {
    "cu_primary_global": joblib.load("models/xgb_imputer_cu_primary_global.joblib"),
    "cu_secondary_global": joblib.load("models/xgb_imputer_cu_secondary_global.joblib"),
}


def impute_missing_values(route_name: str, input_data: dict):
    """Fills missing (None/NaN) numeric values using the correct XGB model."""
    if route_name not in MODELS:
        raise ValueError(f"❌ No trained model found for route '{route_name}'.")

    model_dict = MODELS[route_name]
    df = pd.DataFrame([input_data])
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    df_numeric = df[numeric_cols].replace({None: np.nan})

    # Keep zeros as-is, only fill NaNs
    df_numeric = df_numeric.apply(lambda x: x.where(x != 0, x))

    # Basic mean pre-fill
    imputer = SimpleImputer(strategy="mean")
    df_filled = pd.DataFrame(imputer.fit_transform(df_numeric), columns=df_numeric.columns)

    # ML-based prediction for missing fields
    for col in df_numeric.columns:
        if df_numeric[col].isna().any():
            if col in model_dict:
                try:
                    preds = model_dict[col].predict(df_filled.drop(columns=[col]))
                    df_filled[col] = np.where(df_numeric[col].isna(), preds, df_numeric[col])
                    print(f"✅ ML-imputed '{col}' for {route_name}")
                except Exception as e:
                    print(f"⚠️ Fallback mean for '{col}' (ML failed: {e})")
                    df_filled[col].fillna(df_filled[col].mean(), inplace=True)
            else:
                print(f"⚠️ No model for '{col}', fallback mean used")
                df_filled[col].fillna(df_filled[col].mean(), inplace=True)

    # Safety check: fill any residual NaNs
    df_filled = df_filled.fillna(df_filled.mean()).clip(lower=0)

    # Restore non-numeric fields
    for col in df.columns:
        if col not in numeric_cols:
            df_filled[col] = df[col]

    return df_filled.to_dict(orient="records")[0]


def flatten_inputs(payload: dict) -> dict:
    """Flatten mining, extraction, manufacturing into one dict."""
    return {
        **payload["inputs"]["mining"],
        **payload["inputs"]["extraction"],
        **payload["inputs"]["manufacturing"]
    }


def rebuild_payload(payload: dict, imputed: dict) -> dict:
    """Rebuild the payload in the same structure as input."""
    updated_inputs = payload["inputs"]

    for stage in updated_inputs:
        for key in updated_inputs[stage]:
            val = imputed.get(key, updated_inputs[stage][key])
            if val is None or (isinstance(val, float) and np.isnan(val)):
                val = updated_inputs[stage][key]
            if isinstance(val, (int, float, np.float64, np.int64)):
                updated_inputs[stage][key] = float(val)
            else:
                try:
                    updated_inputs[stage][key] = float(val) if val is not None else 0.0
                except:
                    updated_inputs[stage][key] = 0.0

    payload["inputs"] = updated_inputs
    return payload


if __name__ == "__main__":
    TEST_DIR = "test_payloads"
    test_files = [f for f in os.listdir(TEST_DIR) if f.endswith(".json")]

    print("\n=== 🚀 Copper Imputation Testing ===")

    for file in test_files:
        route_name = file.replace(".json", "")
        print(f"\n🔍 Testing {file} ...")

        with open(os.path.join(TEST_DIR, file)) as f:
            payload = json.load(f)

        flat_inputs = flatten_inputs(payload)
        imputed = impute_missing_values(payload["route"], flat_inputs)
        final_payload = rebuild_payload(payload, imputed)

        print("\n✅ Final Imputed Payload:")
        print(json.dumps(final_payload, indent=2))

    print("\n🎉 All test payloads processed successfully!")
