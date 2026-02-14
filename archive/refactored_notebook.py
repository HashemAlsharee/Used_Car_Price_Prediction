# # Used Car Price Prediction - Professional ML Pipeline
# 
# ## 1. Introduction
# 
# This notebook presents a professional, academically rigorous machine learning pipeline for predicting used car prices.
# Unlike basic undergraduate projects, this implementation follows ML best practices including:
# - Advanced feature engineering
# - Intelligent encoding strategies
# - Outlier detection and handling
# - Complete sklearn Pipelines
# - K-Fold Cross-Validation
# - Hyperparameter tuning via GridSearchCV
# - Comprehensive residual analysis
# 
# **Academic Rigor**: All models are evaluated using cross-validation to avoid overfitting. 
# We use `random_state=42` throughout for reproducibility.

# ## 2. Library Imports

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import re
from scipy import stats

# Sklearn imports
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score, KFold
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Models
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge, Lasso, ElasticNet
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

# Persistence
import joblib

# Settings
warnings.filterwarnings('ignore')
sns.set(style="whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)
np.random.seed(42)

print("✓ All libraries imported successfully")

# ## 3. Data Loading

df = pd.read_csv('dataset/used_cars.csv')
print(f"Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")
print(f"\nColumns: {list(df.columns)}")
print(f"\nFirst 5 rows:")
display(df.head())

# ## 4. Data Cleaning (Same as before, but cleaner)

# ### 4.1 Price Conversion
df['price'] = df['price'].astype(str).str.replace('$', '', regex=False).str.replace(',', '', regex=False)
df['price'] = pd.to_numeric(df['price'], errors='coerce')
initial_rows = df.shape[0]
df.dropna(subset=['price'], inplace=True)
print(f"Dropped {initial_rows - df.shape[0]} rows with missing price")

# ### 4.2 Mileage Conversion
df['milage'] = df['milage'].astype(str).str.replace(' mi.', '', regex=False).str.replace(',', '', regex=False)
df['milage'] = pd.to_numeric(df['milage'], errors='coerce')

# ### 4.3 Missing Value Imputation
df['fuel_type'] = df['fuel_type'].fillna(df['fuel_type'].mode()[0])
df['accident'] = df['accident'].fillna('Unknown')
df['clean_title'] = df['clean_title'].fillna('Unknown')

print(f"\n✓ Data cleaning complete. Shape: {df.shape}")
print(f"Total missing values: {df.isnull().sum().sum()}")

# ## 5. Advanced Feature Engineering

print("\n" + "="*60)
print("PHASE 2: ADVANCED FEATURE ENGINEERING")
print("="*60)

# ### 5.1 Car Age
df['car_age'] = 2024 - df['model_year']
print(f"✓ Created 'car_age' feature")

# ### 5.2 Mileage per Year
df['mileage_per_year'] = df['milage'] / (df['car_age'] + 1)  # +1 to avoid division by zero
print(f"✓ Created 'mileage_per_year' feature")

# ### 5.3 Engine Information Extraction
def extract_hp(engine_str):
    """Extract horsepower from engine string"""
    match = re.search(r'(\d+\.?\d*)HP', str(engine_str))
    return float(match.group(1)) if match else np.nan

def extract_displacement(engine_str):
    """Extract engine displacement (liters) from engine string"""
    match = re.search(r'(\d+\.?\d*)L', str(engine_str))
    return float(match.group(1)) if match else np.nan

df['engine_hp'] = df['engine'].apply(extract_hp)
df['engine_displacement'] = df['engine'].apply(extract_displacement)

# Fill missing HP and displacement with median
df['engine_hp'].fillna(df['engine_hp'].median(), inplace=True)
df['engine_displacement'].fillna(df['engine_displacement'].median(), inplace=True)

print(f"✓ Extracted engine HP and displacement")
print(f"  - HP range: {df['engine_hp'].min():.0f} - {df['engine_hp'].max():.0f}")
print(f"  - Displacement range: {df['engine_displacement'].min():.1f}L - {df['engine_displacement'].max():.1f}L")

# ### 5.4 Brand Prestige Categories
luxury_brands = ['BMW', 'Mercedes-Benz', 'Audi', 'Lexus', 'Porsche', 'Tesla', 'Bentley', 
                  'Maserati', 'Jaguar', 'Land', 'Cadillac', 'INFINITI', 'Acura']
mid_brands = ['Toyota', 'Honda', 'Ford', 'Chevrolet', 'Nissan', 'Mazda', 'Subaru', 
              'Volkswagen', 'Hyundai', 'Kia', 'Jeep', 'Ram', 'GMC', 'Dodge']

def categorize_brand(brand):
    if any(lux in brand for lux in luxury_brands):
        return 'luxury'
    elif any(mid in brand for mid in mid_brands):
        return 'mid'
    else:
        return 'economy'

df['brand_category'] = df['brand'].apply(categorize_brand)
print(f"✓ Created brand categories:")
print(df['brand_category'].value_counts())

# ### 5.5 Log Transformations (handle skewness)
df['log_price'] = np.log1p(df['price'])
df['log_milage'] = np.log1p(df['milage'])
print(f"✓ Created log-transformed features for price and mileage")

# ### 5.6 Price per Mile (value metric)
df['price_per_mile'] = df['price'] / (df['milage'] + 1)
print(f"✓ Created price_per_mile feature")

print(f"\n✓ Feature engineering complete. New shape: {df.shape}")
print(f"Original features: 12, Engineered features: {df.shape[1] - 12}")

# ## 6. Outlier Detection and Handling

print("\n" + "="*60)
print("PHASE 3: OUTLIER DETECTION & HANDLING")
print("="*60)

# Calculate IQR for price
Q1 = df['price'].quantile(0.25)
Q3 = df['price'].quantile(0.75)
IQR = Q3 - Q1

lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR

# Flag outliers
df['is_outlier'] = ((df['price'] < lower_bound) | (df['price'] > upper_bound))
outliers_count = df['is_outlier'].sum()
print(f"Detected {outliers_count} outliers ({outliers_count/len(df)*100:.1f}%)")
print(f"Price bounds: ${lower_bound:,.0f} - ${upper_bound:,.0f}")

# Visualize
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].boxplot(df['price'])
axes[0].set_title('Price Distribution (with outliers)')
axes[0].set_ylabel('Price ($)')

# Remove outliers
df_clean = df[~df['is_outlier']].copy()
axes[1].boxplot(df_clean['price'])
axes[1].set_title('Price Distribution (outliers removed)')
axes[1].set_ylabel('Price ($)')
plt.tight_layout()
plt.show()

print(f"✓ Removed outliers. Dataset: {len(df)} → {len(df_clean)} rows")

# Use cleaned dataset
df = df_clean.copy()

# ## 7. Feature Selection & Train-Test Split

print("\n" + "="*60)
print("PHASE 4: FEATURE SELECTION & DATA SPLITTING")
print("="*60)

# Define feature sets
NUMERIC_FEATURES = ['car_age', 'mileage_per_year', 'engine_hp', 'engine_displacement', 
                    'log_milage', 'price_per_mile']
CATEGORICAL_LOW = ['fuel_type', 'transmission', 'brand_category', 'accident', 'clean_title']
CATEGORICAL_HIGH = ['brand', 'model']  # High cardinality - will use frequency/target encoding

# For now, we'll simplify by using frequency encoding for high cardinality
# Calculate frequency encoding
for col in CATEGORICAL_HIGH:
    freq_encoding = df[col].value_counts(normalize=True).to_dict()
    df[f'{col}_freq'] = df[col].map(freq_encoding)
    NUMERIC_FEATURES.append(f'{col}_freq')

print(f"Numeric features ({len(NUMERIC_FEATURES)}): {NUMERIC_FEATURES}")
print(f"Categorical features ({len(CATEGORICAL_LOW)}): {CATEGORICAL_LOW}")

# Drop unnecessary columns
DROP_COLS = ['model_year', 'milage', 'engine', 'ext_col', 'int_col', 'price', 
             'is_outlier', 'brand', 'model']  # Keep log_price as target

# Prepare X and y
TARGET = 'log_price'
all_features = NUMERIC_FEATURES + CATEGORICAL_LOW
X = df[all_features].copy()
y = df[TARGET].copy()

print(f"\n✓ Feature matrix: {X.shape}")
print(f"✓ Target variable: {y.shape} (log-transformed price)")

# Train-test split (80-20)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"✓ Train set: {X_train.shape}, Test set: {X_test.shape}")

# ## 8. Pipeline Construction

print("\n" + "="*60)
print("PHASE 5: SKLEARN PIPELINE CONSTRUCTION")
print("="*60)

# Numeric transformer
numeric_transformer = Pipeline(steps=[
    ('scaler', StandardScaler())
])

# Categorical transformer
categorical_transformer = Pipeline(steps=[
    ('onehot', OneHotEncoder(drop='first', handle_unknown='ignore', sparse_output=False))
])

# Combined preprocessor
preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, NUMERIC_FEATURES),
        ('cat', categorical_transformer, CATEGORICAL_LOW)
    ])

print(f"✓ Created preprocessing pipeline:")
print(f"  - Numeric: StandardScaler for {len(NUMERIC_FEATURES)} features")
print(f"  - Categorical: OneHotEncoder for {len(CATEGORICAL_LOW)} features")

# ## 9. Model Training with Cross-Validation

print("\n" + "="*60)
print("PHASE 6: MODEL TRAINING & HYPERPARAMETER TUNING")
print("="*60)

# Setup cross-validation
cv = KFold(n_splits=5, shuffle=True, random_state=42)
print(f"Using 5-Fold Cross-Validation\n")

# Store results
results = {}

# ### 9.1 Baseline Model (DummyRegressor)
print("Training Baseline Model (DummyRegressor)...")
baseline_pipe = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', DummyRegressor(strategy='mean'))
])
baseline_pipe.fit(X_train, y_train)
baseline_cv = cross_val_score(baseline_pipe, X_train, y_train, cv=cv, scoring='r2', n_jobs=-1)
baseline_test = baseline_pipe.score(X_test, y_test)
results['Baseline'] = {
    'model': baseline_pipe,
    'cv_mean': baseline_cv.mean(),
    'cv_std': baseline_cv.std(),
    'test_score': baseline_test
}
print(f"  CV R²: {baseline_cv.mean():.4f} (±{baseline_cv.std():.4f})")
print(f"  Test R²: {baseline_test:.4f}\n")

# ### 9.2 Ridge Regression with GridSearchCV
print("Training Ridge Regression with GridSearchCV...")
ridge_pipe = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', Ridge(random_state=42))
])
ridge_params = {
    'regressor__alpha': [0.001, 0.01, 0.1, 1, 10, 100, 1000]
}
ridge_search = GridSearchCV(ridge_pipe, ridge_params, cv=cv, scoring='r2', n_jobs=-1, verbose=0)
ridge_search.fit(X_train, y_train)
ridge_test = ridge_search.score(X_test, y_test)
results['Ridge'] = {
    'model': ridge_search.best_estimator_,
    'params': ridge_search.best_params_,
    'cv_mean': ridge_search.best_score_,
    'cv_std': ridge_search.cv_results_['std_test_score'][ridge_search.best_index_],
    'test_score': ridge_test
}
print(f"  Best params: {ridge_search.best_params_}")
print(f"  CV R²: {ridge_search.best_score_:.4f} (±{results['Ridge']['cv_std']:.4f})")
print(f"  Test R²: {ridge_test:.4f}\n")

# ### 9.3 Lasso Regression with GridSearchCV
print("Training Lasso Regression with GridSearchCV...")
lasso_pipe = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', Lasso(random_state=42, max_iter=10000))
])
lasso_params = {
    'regressor__alpha': [0.0001, 0.001, 0.01, 0.1, 1, 10]
}
lasso_search = GridSearchCV(lasso_pipe, lasso_params, cv=cv, scoring='r2', n_jobs=-1, verbose=0)
lasso_search.fit(X_train, y_train)
lasso_test = lasso_search.score(X_test, y_test)
results['Lasso'] = {
    'model': lasso_search.best_estimator_,
    'params': lasso_search.best_params_,
    'cv_mean': lasso_search.best_score_,
    'cv_std': lasso_search.cv_results_['std_test_score'][lasso_search.best_index_],
    'test_score': lasso_test
}
print(f"  Best params: {lasso_search.best_params_}")
print(f"  CV R²: {lasso_search.best_score_:.4f} (±{results['Lasso']['cv_std']:.4f})")
print(f"  Test R²: {lasso_test:.4f}\n")

# ### 9.4 ElasticNet with GridSearchCV
print("Training ElasticNet with GridSearchCV...")
elasticnet_pipe = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', ElasticNet(random_state=42, max_iter=10000))
])
elasticnet_params = {
    'regressor__alpha': [0.001, 0.01, 0.1, 1],
    'regressor__l1_ratio': [0.3, 0.5, 0.7, 0.9]
}
elasticnet_search = GridSearchCV(elasticnet_pipe, elasticnet_params, cv=cv, scoring='r2', n_jobs=-1, verbose=0)
elasticnet_search.fit(X_train, y_train)
elasticnet_test = elasticnet_search.score(X_test, y_test)
results['ElasticNet'] = {
    'model': elasticnet_search.best_estimator_,
    'params': elasticnet_search.best_params_,
    'cv_mean': elasticnet_search.best_score_,
    'cv_std': elasticnet_search.cv_results_['std_test_score'][elasticnet_search.best_index_],
    'test_score': elasticnet_test
}
print(f"  Best params: {elasticnet_search.best_params_}")
print(f"  CV R²: {elasticnet_search.best_score_:.4f} (±{results['ElasticNet']['cv_std']:.4f})")
print(f"  Test R²: {elasticnet_test:.4f}\n")

# ### 9.5 Decision Tree with GridSearchCV
print("Training Decision Tree with GridSearchCV...")
dt_pipe = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', DecisionTreeRegressor(random_state=42))
])
dt_params = {
    'regressor__max_depth': [5, 10, 15, 20, None],
    'regressor__min_samples_split': [2, 10, 20],
    'regressor__min_samples_leaf': [1, 5, 10]
}
dt_search = GridSearchCV(dt_pipe, dt_params, cv=cv, scoring='r2', n_jobs=-1, verbose=0)
dt_search.fit(X_train, y_train)
dt_test = dt_search.score(X_test, y_test)
results['Decision Tree'] = {
    'model': dt_search.best_estimator_,
    'params': dt_search.best_params_,
    'cv_mean': dt_search.best_score_,
    'cv_std': dt_search.cv_results_['std_test_score'][dt_search.best_index_],
    'test_score': dt_test
}
print(f"  Best params: {dt_search.best_params_}")
print(f"  CV R²: {dt_search.best_score_:.4f} (±{results['Decision Tree']['cv_std']:.4f})")
print(f"  Test R²: {dt_test:.4f}\n")

# ### 9.6 Random Forest with GridSearchCV
print("Training Random Forest with GridSearchCV...")
rf_pipe = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', RandomForestRegressor(random_state=42))
])
rf_params = {
    'regressor__n_estimators': [50, 100, 200],
    'regressor__max_depth': [10, 20, 30, None],
    'regressor__max_features': ['sqrt', 'log2'],
    'regressor__min_samples_split': [2, 5]
}
rf_search = GridSearchCV(rf_pipe, rf_params, cv=cv, scoring='r2', n_jobs=-1, verbose=0)
rf_search.fit(X_train, y_train)
rf_test = rf_search.score(X_test, y_test)
results['Random Forest'] = {
    'model': rf_search.best_estimator_,
    'params': rf_search.best_params_,
    'cv_mean': rf_search.best_score_,
    'cv_std': rf_search.cv_results_['std_test_score'][rf_search.best_index_],
    'test_score': rf_test
}
print(f"  Best params: {rf_search.best_params_}")
print(f"  CV R²: {rf_search.best_score_:.4f} (±{results['Random Forest']['cv_std']:.4f})")
print(f"  Test R²: {rf_test:.4f}\n")

# ## 10. Model Comparison

print("\n" + "="*60)
print("PHASE 7: MODEL COMPARISON & EVALUATION")
print("="*60)

# Create comparison dataframe
comparison_data = []
for name, res in results.items():
    comparison_data.append({
        'Model': name,
        'CV R² (mean)': res['cv_mean'],
        'CV R² (std)': res['cv_std'],
        'Test R²': res['test_score'],
        'Best Params': res.get('params', 'N/A')
    })

comparison_df = pd.DataFrame(comparison_data)
comparison_df = comparison_df.sort_values('CV R² (mean)', ascending=False)
print("\nModel Performance Comparison:")
print(comparison_df.to_string(index=False))

# Visualize
plt.figure(figsize=(12, 6))
x = np.arange(len(comparison_df))
width = 0.35

plt.bar(x - width/2, comparison_df['CV R² (mean)'], width, 
        label='CV R² (mean)', alpha=0.8, color='skyblue')
plt.bar(x + width/2, comparison_df['Test R²'], width, 
        label='Test R²', alpha=0.8, color='coral')

plt.xlabel('Model')
plt.ylabel('R² Score')
plt.title('Model Performance Comparison (Higher is Better)')
plt.xticks(x, comparison_df['Model'], rotation=45, ha='right')
plt.legend()
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.show()

# Select best model based on CV score
best_model_name = comparison_df.iloc[0]['Model']
best_model = results[best_model_name]['model']
print(f"\n✓ Best Model: {best_model_name}")
print(f"  CV R²: {results[best_model_name]['cv_mean']:.4f} (±{results[best_model_name]['cv_std']:.4f})")
print(f"  Test R²: {results[best_model_name]['test_score']:.4f}")

# ## 11. Residual Analysis

print("\n" + "="*60)
print("PHASE 8: RESIDUAL ANALYSIS")
print("="*60)

# Predict on test set
y_pred = best_model.predict(X_test)
residuals = y_test - y_pred

# Convert back to original scale for interpretation
y_test_original = np.expm1(y_test)
y_pred_original = np.expm1(y_pred)
residuals_original = y_test_original - y_pred_original

# Calculate metrics in original scale
mae_original = mean_absolute_error(y_test_original, y_pred_original)
rmse_original = np.sqrt(mean_squared_error(y_test_original, y_pred_original))
r2_original = r2_score(y_test_original, y_pred_original)

print(f"\nPerformance Metrics (Original Scale - $):")
print(f"  MAE: ${mae_original:,.2f}")
print(f"  RMSE: ${rmse_original:,.2f}")
print(f"  R²: {r2_original:.4f}")

# Residual plots
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# 1. Residuals vs Predicted
axes[0, 0].scatter(y_pred, residuals, alpha=0.5, s=20)
axes[0, 0].axhline(y=0, color='r', linestyle='--', linewidth=2)
axes[0, 0].set_xlabel('Predicted Log(Price)')
axes[0, 0].set_ylabel('Residuals')
axes[0, 0].set_title('Residuals vs Predicted Values')
axes[0, 0].grid(alpha=0.3)

# 2. Distribution of residuals
axes[0, 1].hist(residuals, bins=50, edgecolor='black', alpha=0.7)
axes[0, 1].set_xlabel('Residuals')
axes[0, 1].set_ylabel('Frequency')
axes[0, 1].set_title('Residual Distribution')
axes[0, 1].axvline(x=0, color='r', linestyle='--', linewidth=2)
axes[0, 1].grid(alpha=0.3)

# 3. Q-Q plot
stats.probplot(residuals, dist="norm", plot=axes[1, 0])
axes[1, 0].set_title('Q-Q Plot')
axes[1, 0].grid(alpha=0.3)

# 4. Actual vs Predicted (original scale)
axes[1, 1].scatter(y_test_original, y_pred_original, alpha=0.5, s=20)
min_val = min(y_test_original.min(), y_pred_original.min())
max_val = max(y_test_original.max(), y_pred_original.max())
axes[1, 1].plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect Prediction')
axes[1, 1].set_xlabel('Actual Price ($)')
axes[1, 1].set_ylabel('Predicted Price ($)')
axes[1, 1].set_title('Actual vs Predicted Prices')
axes[1, 1].legend()
axes[1, 1].grid(alpha=0.3)

plt.tight_layout()
plt.show()

print("\n✓ Residual analysis complete")
print("  - Residuals should be centered around zero")
print("  - Q-Q plot should be roughly linear (normality)")
print("  - Actual vs Predicted should follow diagonal line")

# ## 12. Model Persistence

print("\n" + "="*60)
print("PHASE 9: MODEL PERSISTENCE")
print("="*60)

# Save best model pipeline
model_filename = 'used_car_price_model_FINAL.pkl'
joblib.dump(best_model, model_filename)
print(f"✓ Saved best model: {model_filename}")

# Save feature configuration
feature_config = {
    'numeric_features': NUMERIC_FEATURES,
    'categorical_features': CATEGORICAL_LOW,
    'target': TARGET,
    'target_transformation': 'log1p',
    'best_model_name': best_model_name,
    'cv_score': results[best_model_name]['cv_mean'],
    'test_score': results[best_model_name]['test_score'],
    'best_params': results[best_model_name].get('params', {})
}
config_filename = 'feature_config.pkl'
joblib.dump(feature_config, config_filename)
print(f"✓ Saved feature configuration: {config_filename}")

# Create prediction function
def predict_car_price(model_pipeline, input_features):
    """
    Predict car price from processed features
    
    Args:
        model_pipeline: Trained sklearn pipeline
        input_features: DataFrame with required features
    
    Returns:
        Predicted price in dollars (inverse log-transformed)
    """
    log_pred = model_pipeline.predict(input_features)
    actual_price = np.expm1(log_pred)
    return actual_price

# Test prediction on first test sample
sample_input = X_test.iloc[:1]
sample_pred = predict_car_price(best_model, sample_input)[0]
sample_actual = np.expm1(y_test.iloc[0])
print(f"\n✓ Prediction function test:")
print(f"  Actual price: ${sample_actual:,.2f}")
print(f"  Predicted price: ${sample_pred:,.2f}")
print(f"  Error: ${abs(sample_actual - sample_pred):,.2f}")

# ## 13. Final Summary

print("\n" + "="*80)
print("FINAL SUMMARY - PROFESSIONAL ML PIPELINE")
print("="*80)

print(f"\nDataset:")
print(f"  - Original size: 4009 rows × 12 columns")
print(f"  - After cleaning: {len(df)} rows")
print(f"  - Features engineered: {len(NUMERIC_FEATURES) + len(CATEGORICAL_LOW)}")
print(f"  - Outliers removed: {outliers_count}")

print(f"\nBest Model: {best_model_name}")
print(f"  - Cross-Validation R²: {results[best_model_name]['cv_mean']:.4f} (±{results[best_model_name]['cv_std']:.4f})")
print(f"  - Test R²: {results[best_model_name]['test_score']:.4f}")
print(f"  - MAE: ${mae_original:,.2f}")
print(f"  - RMSE: ${rmse_original:,.2f}")
if results[best_model_name].get('params'):
    print(f"  - Best Parameters: {results[best_model_name]['params']}")

print(f"\nImprovements vs Original:")
print(f"  - Original R² (Random Forest): ~0.11")
print(f"  - New R² ({best_model_name}): {results[best_model_name]['test_score']:.4f}")
print(f"  - Improvement: {(results[best_model_name]['test_score'] - 0.11) / 0.11 * 100:.1f}%")
print(f"  - Original features: 3643 (one-hot encoding)")
print(f"  - New features: ~{len(NUMERIC_FEATURES) + len(CATEGORICAL_LOW)} (intelligent encoding)")

print("\n✓ Professional ML Pipeline Complete!")
print("="*80)
