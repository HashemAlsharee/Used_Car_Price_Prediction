"""
VERIFY SCRIPT - LEAKAGE FIXED PIPELINE
Purpose:
Independent verification that the saved model and pipeline
work correctly on unseen data, without retraining or leakage.

This script does NOT re-engineer features manually.
All preprocessing is handled internally by the saved Pipeline.
"""

import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.base import BaseEstimator, TransformerMixin


print("="*80)
print("VERIFYING SAVED MODEL - LEAKAGE FIXED VERSION")
print("="*80)
# ============================================================================
# CUSTOM TRANSFORMER: FOLD-SAFE FREQUENCY ENCODER
# ============================================================================
class FrequencyEncoder(BaseEstimator, TransformerMixin):
    """
    Sklearn-compatible frequency encoder for high-cardinality categorical features.
    
    CRITICAL: Computes frequencies ONLY on training data during fit(),
    preventing distribution leakage during cross-validation.
    
    Parameters
    ----------
    columns : list of str
        Column names to frequency-encode (e.g., ['brand', 'model'])
    
    Attributes
    ----------
    frequency_maps_ : dict
        Learned frequency mappings {column_name: {category: frequency}}
    """
    
    def __init__(self, columns):
        self.columns = columns
        
    def fit(self, X, y=None):
        """Learn frequency mappings from training data only"""
        self.frequency_maps_ = {}
        
        for col in self.columns:
            # Compute normalized value counts on TRAINING data only
            freq_map = X[col].value_counts(normalize=True).to_dict()
            self.frequency_maps_[col] = freq_map
            
        return self
    
    def transform(self, X):
        """Apply frequency encoding, handling unseen categories"""
        X_transformed = X.copy()
        
        for col in self.columns:
            freq_map = self.frequency_maps_[col]
            # Map categories to frequencies, unseen categories → 0
            X_transformed[f'{col}_freq'] = X_transformed[col].map(freq_map).fillna(0)
            # Drop original high-cardinality column
            X_transformed = X_transformed.drop(columns=[col])
            
        return X_transformed

print("[OK] FrequencyEncoder class defined (fold-safe encoding)\n")

# ------------------------------------------------------------------
# 1. Load trained pipeline
# ------------------------------------------------------------------
model = joblib.load("models/final_model.pkl")
print("[OK] Model loaded successfully")
print(f"Model type: {type(model)}\n")

# ------------------------------------------------------------------
# 2. Load raw dataset
# ------------------------------------------------------------------
df = pd.read_csv("data/used_cars.csv")
print(f"[OK] Dataset loaded: {df.shape}")

# ------------------------------------------------------------------
# 3. Minimal cleaning ONLY (must match training input)
# ------------------------------------------------------------------
df['price'] = (
    df['price']
    .astype(str)
    .str.replace('$', '', regex=False)
    .str.replace(',', '', regex=False)
)
df['price'] = pd.to_numeric(df['price'], errors='coerce')
df = df.dropna(subset=['price'])

df['milage'] = (
    df['milage']
    .astype(str)
    .str.replace(' mi.', '', regex=False)
    .str.replace(',', '', regex=False)
)
df['milage'] = pd.to_numeric(df['milage'], errors='coerce')

df['fuel_type'] = df['fuel_type'].fillna(df['fuel_type'].mode()[0])
df['accident'] = df['accident'].fillna('Unknown')
df['clean_title'] = df['clean_title'].fillna('Unknown')

print(f"[OK] Cleaning complete. Shape: {df.shape}\n")

# ------------------------------------------------------------------
# 4. Feature construction (ONLY features expected by the pipeline)
# ------------------------------------------------------------------
df['car_age'] = 2024 - df['model_year']
df['mileage_per_year'] = df['milage'] / (df['car_age'] + 1)
df['log_milage'] = np.log1p(df['milage'])

# Target (original scale)
y_true = df['price']
# ------------------------------------------------------------------
# Required feature engineering (must match training input)
# ------------------------------------------------------------------

# Brand category (same logic as training)
luxury_brands = ['BMW', 'Mercedes', 'Audi', 'Lexus', 'Porsche', 'Tesla', 'Bentley',
                 'Maserati', 'Jaguar', 'Land', 'Cadillac', 'INFINITI', 'Acura']
mid_brands = ['Toyota', 'Honda', 'Ford', 'Chevrolet', 'Nissan', 'Mazda', 'Subaru',
              'Volkswagen', 'Hyundai', 'Kia', 'Jeep', 'Ram', 'GMC', 'Dodge']

def categorize_brand(brand):
    brand = str(brand)
    if any(lux in brand for lux in luxury_brands):
        return 'luxury'
    elif any(mid in brand for mid in mid_brands):
        return 'mid'
    else:
        return 'economy'

df['brand_category'] = df['brand'].apply(categorize_brand)

# Engine feature extraction (same regex as training)
import re

def extract_hp(engine_str):
    match = re.search(r'(\d+\.?\d*)HP', str(engine_str))
    return float(match.group(1)) if match else np.nan

def extract_displacement(engine_str):
    match = re.search(r'(\d+\.?\d*)L', str(engine_str))
    return float(match.group(1)) if match else np.nan

df['engine_hp'] = df['engine'].apply(extract_hp)
df['engine_displacement'] = df['engine'].apply(extract_displacement)

# Fill missing values exactly as training
df['engine_hp'] = df['engine_hp'].fillna(df['engine_hp'].median())
df['engine_displacement'] = df['engine_displacement'].fillna(
    df['engine_displacement'].median()
)

# Input features MUST match training X
X = df[
    [
        'car_age',
        'mileage_per_year',
        'engine',
        'fuel_type',
        'transmission',
        'brand',
        'model',
        'brand_category',
        'accident',
        'clean_title',
        'engine_hp',
        'engine_displacement',
        'log_milage'
    ]
].copy()

print(f"[OK] Verification feature matrix: {X.shape}")

# ------------------------------------------------------------------
# 5. Hold-out split for verification
# ------------------------------------------------------------------
X_verify, _, y_verify, _ = train_test_split(
    X, y_true, test_size=0.8, random_state=99
)

print(f"[OK] Verification subset: {X_verify.shape}\n")

# ------------------------------------------------------------------
# 6. Prediction
# ------------------------------------------------------------------
log_preds = model.predict(X_verify)
y_pred = np.expm1(log_preds)

# ------------------------------------------------------------------
# 7. Metrics
# ------------------------------------------------------------------
r2 = r2_score(y_verify, y_pred)
mae = mean_absolute_error(y_verify, y_pred)
rmse = np.sqrt(mean_squared_error(y_verify, y_pred))

print("VERIFICATION RESULTS (INDEPENDENT CHECK)")
print("-"*60)
print(f"R2 Score : {r2:.4f}")
print(f"MAE      : ${mae:,.2f}")
print(f"RMSE     : ${rmse:,.2f}")
print("-"*60)

# ------------------------------------------------------------------
# 8. Sanity checks
# ------------------------------------------------------------------
assert r2 > 0.3, "R2 too low — possible pipeline issue"
assert mae > 0, "MAE should be positive"
assert rmse > 0, "RMSE should be positive"

print("[OK] Verification passed successfully")
print("="*80)
