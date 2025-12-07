import pandas as pd
import numpy as np
import joblib
from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
import os

os.makedirs("models", exist_ok=True)

process_files = {
    "cu_primary_global": "datasets/cu_primary_global_dataset.csv",
    "cu_secondary_global": "datasets/cu_secondary_global_dataset.csv"
}

def train_combined_model(route_name, file_path):
    print(f"\n🧩 Training route: {route_name}")

    df = pd.read_csv(file_path)
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.dropna(how='all', axis=1, inplace=True)

    numeric_df = df.select_dtypes(include=[np.number])
    imputer = SimpleImputer(strategy="mean")
    numeric_df[:] = imputer.fit_transform(numeric_df)

    model_dict = {}

    for col in numeric_df.columns:
        y = numeric_df[col]
        X = numeric_df.drop(columns=[col])

        if y.isna().sum() > len(y) * 0.95:
            print(f"⚠️ Skipping {col} — too many missing values.")
            continue

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        model = XGBRegressor(
            n_estimators=150,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            n_jobs=-1,
        )

        try:
            model.fit(X_train, y_train)
            model_dict[col] = model
            print(f"✅ Trained model for '{col}'")
        except Exception as e:
            print(f"⚠️ Could not train model for '{col}': {e}")

    output_path = f"models/xgb_imputer_{route_name}.joblib"
    joblib.dump(model_dict, output_path)
    print(f"💾 Saved combined model for {route_name} at {output_path}")


if __name__ == "__main__":
    print("\n=== 🚀 Training XGBoost Imputation Models for Copper ===")
    for route, file in process_files.items():
        train_combined_model(route, file)
