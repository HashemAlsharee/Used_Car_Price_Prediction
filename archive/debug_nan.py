import pandas as pd
import numpy as np
import re

# Load and clean
df = pd.read_csv('dataset/used_cars.csv')
df['price'] = df['price'].astype(str).str.replace('$', '', regex=False).str.replace(',', '', regex=False)
df['price'] = pd.to_numeric(df['price'], errors='coerce')
df.dropna(subset=['price'], inplace=True)

df['milage'] = df['milage'].astype(str).str.replace(' mi.', '', regex=False).str.replace(',', '', regex=False)
df['milage'] = pd.to_numeric(df['milage'], errors='coerce')

df['fuel_type'] = df['fuel_type'].fillna(df['fuel_type'].mode()[0])
df['accident'] = df['accident'].fillna('Unknown')
df['clean_title'] = df['clean_title'].fillna('Unknown')

# Feature engineering
df['car_age'] = 2024 - df['model_year']
df['mileage_per_year'] = df['milage'] / (df['car_age'] + 1)

def extract_hp(engine_str):
    match = re.search(r'(\d+\.?\d*)HP', str(engine_str))
    return float(match.group(1)) if match else np.nan

def extract_displacement(engine_str):
    match = re.search(r'(\d+\.?\d*)L', str(engine_str))
    return float(match.group(1)) if match else np.nan

df['engine_hp'] = df['engine'].apply(extract_hp)
df['engine_displacement'] = df['engine'].apply(extract_displacement)
df['engine_hp'].fillna(df['engine_hp'].median(), inplace=True)
df['engine_displacement'].fillna(df['engine_displacement'].median(), inplace=True)

luxury_brands = ['BMW', 'Mercedes', 'Audi', 'Lexus', 'Porsche', 'Tesla', 'Bentley', 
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
df['log_price'] = np.log1p(df['price'])
df['log_milage'] = np.log1p(df['milage'])


# Outlier removal
Q1 = df['price'].quantile(0.25)
Q3 = df['price'].quantile(0.75)
IQR = Q3 - Q1
lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR
df['is_outlier'] = ((df['price'] < lower_bound) | (df['price'] > upper_bound))
df = df[~df['is_outlier']].copy()

# Frequency encoding
CATEGORICAL_HIGH = ['brand', 'model']
NUMERIC_FEATURES = ['car_age', 'mileage_per_year', 'engine_hp', 'engine_displacement', 
                    'log_milage', 'price_per_mile']

for col in CATEGORICAL_HIGH:
    freq_encoding = df[col].value_counts(normalize=True).to_dict()
    df[f'{col}_freq'] = df[col].map(freq_encoding).fillna(0)
    NUMERIC_FEATURES.append(f'{col}_freq')

CATEGORICAL_LOW = ['fuel_type', 'transmission', 'brand_category', 'accident', 'clean_title']
TARGET = 'log_price'

all_features = NUMERIC_FEATURES + CATEGORICAL_LOW
X = df[all_features].copy()
y = df[TARGET].copy()

print("Checking for NaNs in X:")
print(X.isnull().sum())
print("\nAny NaNs:", X.isnull().any().any())
print("\nX dtypes:")
print(X.dtypes)
print("\nX shape:", X.shape)
